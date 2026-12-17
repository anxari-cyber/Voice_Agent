"""Voice ID ("only my voice"): answer the enrolled user only, ignore other people's speech.

Noise suppression keeps voices on purpose, so someone talking behind you used to start (or
interrupt) a turn. Each turn's audio is turned into a speaker embedding (a vector that describes
the voice, not the words) and compared with your enrolled voice (cosine similarity).

Model: 3D-Speaker CAM++ zh-en "common advanced" (Apache-2.0, 28 MB, ONNX from sherpa-onnx's
speaker-recognition release), ~36 ms per 2 s of speech on the CPU. Chosen 2026-12-15 on the
user's own recordings: the only one of three candidates that kept every take of the user
(different mics and days, enrolled from muffled AirPods) above every other voice (7 male TTS
voices, 3 real speakers): lowest user 0.22, highest other 0.19. CAM++ en: overlap (0.00 vs 0.18);
WeSpeaker ResNet34: overlap (0.14 vs 0.21). Enrolled and used through the same mic, scores are
higher; `voice_id_threshold` is calibrated from the scores logged with every turn.

Features: Kaldi fbank (80 mel, 25/10 ms, no dither, povey window for 3D-Speaker models, as
their training code: torchaudio kaldi.fbank defaults), mean-normalised over time, from onnx-asr's
NumPy preprocessor (no extra dependency).
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000


class SpeakerEmbedder:
    """Audio (16 kHz float32) -> unit-length speaker embedding."""

    def __init__(self, model_path: Path | str, threads: int = 1) -> None:
        import onnxruntime as ort
        from onnx_asr.preprocessors.numpy_preprocessor import KaldiPreprocessorNumpy

        self.path = Path(model_path)
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = threads  # leave the cores to Parakeet and the audio threads
        self.session = ort.InferenceSession(str(self.path), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        self.scale = 1.0 if meta.get("normalize_samples", "1") == "1" else 32768.0
        self.features = KaldiPreprocessorNumpy("wespeaker")  # 80 mel, hamming, snip edges
        if meta.get("framework") == "3d-speaker":
            self.features._window = (np.hanning(400) ** 0.85).astype(np.float32)  # povey window
        self.input = self.session.get_inputs()[0].name
        self.name = self.path.stem
        self._lock = threading.Lock()

    def embed(self, audio: np.ndarray) -> np.ndarray:
        audio = (np.asarray(audio, dtype=np.float32).reshape(-1) * self.scale)[None]
        if audio.shape[1] < 400:  # shorter than one 25 ms frame
            audio = np.pad(audio, ((0, 0), (0, 400 - audio.shape[1])))
        feats, _ = self.features(audio, np.array([audio.shape[1]], dtype=np.int64))
        feats = (feats - feats.mean(axis=1, keepdims=True)).astype(np.float32)
        with self._lock:
            vector = self.session.run(None, {self.input: feats})[0][0]
        return vector / (np.linalg.norm(vector) + 1e-9)


@dataclass
class VoiceProfile:
    """Your enrolled voice: the mean of the enrolment clips' embeddings (unit length)."""

    model: str
    embedding: np.ndarray
    clips: int
    seconds: float
    created: str
    self_scores: list[float]  # each enrolment clip vs the profile: how consistent you were

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "model": self.model, "embedding": [round(float(v), 6) for v in self.embedding],
            "clips": self.clips, "seconds": round(self.seconds, 1), "created": self.created,
            "self_scores": [round(s, 3) for s in self.self_scores],
        }, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> VoiceProfile | None:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            vector = np.asarray(data["embedding"], dtype=np.float32)
            return cls(data["model"], vector / (np.linalg.norm(vector) + 1e-9), int(data["clips"]),
                       float(data["seconds"]), str(data.get("created", "")), list(data.get("self_scores", [])))
        except (OSError, ValueError, KeyError, TypeError):
            return None


@dataclass(frozen=True)
class VoiceCheck:
    score: float  # cosine similarity with your profile (-1..1)
    ok: bool  # treated as you
    seconds: float  # speech judged
    threshold: float

    def describe(self) -> str:
        return f"{'your voice' if self.ok else 'not your voice'} ({self.score:.2f})"


@dataclass(frozen=True)
class VoiceSplit:
    """A turn split by voice (VoiceID.split)."""

    mine: float  # seconds of your speech
    other: float  # seconds of someone else's speech
    labels: list[str]  # per 0.5 s: "me" | "other" | "" (silence)
    scores: list[float]  # each judged window vs your voice
    keep: np.ndarray | None  # both voices: the audio with the other voice silenced, else None

    @property
    def mixed(self) -> bool:
        return self.mine > 0 and self.other > 0


class VoiceID:
    """The gate: is this turn the enrolled user? Without a profile every turn passes."""

    def __init__(self, embedder: SpeakerEmbedder, profile_path: Path, threshold: float = 0.25,
                 short_s: float = 1.0, short_threshold: float = 0.25) -> None:
        self.embedder = embedder
        self.profile_path = Path(profile_path)
        self.threshold = threshold
        self.short_s = short_s  # under this much speech an embedding is less reliable ...
        self.short_threshold = short_threshold  # ... so a lower bar ("Stop." must still work)
        self.profile = VoiceProfile.load(self.profile_path)
        if self.profile is not None and self.profile.model != embedder.name:
            self.profile = None  # enrolled with another model: enrol again

    @property
    def enrolled(self) -> bool:
        return self.profile is not None

    def check(self, audio: np.ndarray) -> VoiceCheck | None:
        """None when there is no profile (nothing to compare with)."""
        profile = self.profile
        if profile is None or audio is None or len(audio) == 0:
            return None
        seconds = len(audio) / SAMPLE_RATE
        score = float(self.embedder.embed(audio) @ profile.embedding)
        threshold = self.short_threshold if seconds < self.short_s else self.threshold
        return VoiceCheck(round(score, 3), score >= threshold, round(seconds, 2), threshold)

    def split(self, audio: np.ndarray, threshold: float = 0.42, window_s: float = 1.0,
              hop_s: float = 0.5, edge_mean: float = 0.33) -> VoiceSplit | None:
        """Who spoke when: 1 s windows every 0.5 s, each compared with your voice. Someone
        talking in the same turn as you (before, after or between your words) is found here,
        where a score for the whole turn only gives an average of both voices (measured
        2026-12-17 on the headset: your windows 0.45-0.85, a friend's 0.07-0.36, whole mixed
        turns 0.41-0.47). None without a profile or with less than one window of audio."""
        profile = self.profile
        if profile is None or audio is None or len(audio) < window_s * SAMPLE_RATE:
            return None
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        frame = SAMPLE_RATE // 100  # 10 ms
        levels = np.sqrt(np.mean(audio[: len(audio) // frame * frame].reshape(-1, frame) ** 2, axis=1))
        loud = float(np.percentile(levels, 95))
        if loud <= 0:
            return None
        active = levels > max(loud * 10 ** (-30 / 20), 1e-5)  # speech: within 30 dB of the loudest
        win, hop = int(window_s * SAMPLE_RATE), int(hop_s * SAMPLE_RATE)
        slots = int(np.ceil(len(audio) / hop))
        sums, counts, best = np.zeros(slots), np.zeros(slots), np.full(slots, -1.0)
        scores: list[float] = []
        for start in range(0, max(1, len(audio) - win + hop), hop):
            first, last = start // frame, min(len(active), (start + win) // frame)
            if last <= first or active[first:last].mean() < 0.3:
                continue  # mostly silence: nothing to judge
            score = float(self.embedder.embed(audio[start : start + win]) @ profile.embedding)
            scores.append(score)
            for slot in range(start // hop, min(slots, (start + win) // hop)):
                sums[slot] += score
                counts[slot] += 1
                best[slot] = max(best[slot], score)
        if not scores:
            return None
        slot_level = np.array([float(np.sqrt(np.mean(audio[i * hop : (i + 1) * hop] ** 2)))
                               for i in range(slots)])
        speaking = [i for i in range(slots) if counts[i]]
        loudest = float(np.max(slot_level[speaking])) if speaking else 0.0
        labels = []  # per 0.5 s slot: "me" | "other" | "" (silence)
        for slot in range(slots):
            first, last = slot * hop // frame, min(len(active), (slot + 1) * hop // frame)
            speech = last > first and active[first:last].mean() >= 0.2
            if counts[slot] == 0 or not speech:
                labels.append("")
            else:
                # Yours: its windows average `threshold`, or (the edges of your words) a window
                # over it is clearly you, the average isn't mostly someone else, and it's within
                # 6 dB of the turn's loudest speech (you are the one at the mic). The average alone cut your words' edges
                # (a window half you, half silence or a friend scores low): live 14:49, your
                # 1.5 s question was counted as 0.5 s and the turn dropped. The loudness check
                # keeps a quiet stretch (a friend across the room, noise) that happens to score
                # one high window from growing into "you" (live 14:48: one 0.47 at -57 dB).
                mean = sums[slot] / counts[slot]
                yours = mean >= threshold or (best[slot] >= threshold and mean >= edge_mean
                                              and slot_level[slot] >= loudest / 2)
                labels.append("me" if yours else "other")
        mine = labels.count("me") * hop_s
        other = labels.count("other") * hop_s
        keep = audio.copy()
        for slot, label in enumerate(labels):
            if label == "other":
                keep[slot * hop : (slot + 1) * hop] = 0.0
        return VoiceSplit(round(mine, 2), round(other, 2), labels, [round(s, 3) for s in scores],
                          keep if mine and other else None)

    def set_profile(self, profile: VoiceProfile) -> None:
        profile.save(self.profile_path)
        self.profile = profile

    def forget(self) -> None:
        self.profile = None
        self.profile_path.unlink(missing_ok=True)


class Enrollment:
    """Collects your sentences until there is enough speech for a profile."""

    def __init__(self, embedder: SpeakerEmbedder, min_seconds: float = 15.0, min_clips: int = 4,
                 min_clip_s: float = 1.0) -> None:
        self.embedder = embedder
        self.min_seconds, self.min_clips, self.min_clip_s = min_seconds, min_clips, min_clip_s
        self.vectors: list[np.ndarray] = []
        self.seconds = 0.0

    def add(self, audio: np.ndarray) -> bool:
        """Add one sentence. False if it was too short to use."""
        seconds = len(audio) / SAMPLE_RATE
        if seconds < self.min_clip_s:
            return False
        self.vectors.append(self.embedder.embed(audio))
        self.seconds += seconds
        return True

    @property
    def done(self) -> bool:
        return len(self.vectors) >= self.min_clips and self.seconds >= self.min_seconds

    @property
    def progress(self) -> float:
        return min(1.0, min(len(self.vectors) / self.min_clips, self.seconds / self.min_seconds))

    def profile(self) -> VoiceProfile:
        mean = np.mean(self.vectors, axis=0)
        mean = mean / (np.linalg.norm(mean) + 1e-9)
        return VoiceProfile(self.embedder.name, mean, len(self.vectors), self.seconds,
                            time.strftime("%Y-%m-%d %H:%M"), [float(v @ mean) for v in self.vectors])


ENROLL_SENTENCES = (
    "Hello Nexa, this is my voice, please remember how I sound.",
    "I work with Idara Al Khair, and I use you every day for my tasks.",
    "Tell me the weather for tomorrow and remind me about my meeting at ten.",
    "Open my project folder and read the first file out loud for me.",
    "Thank you, that is all for now. We can talk again later.",
)
