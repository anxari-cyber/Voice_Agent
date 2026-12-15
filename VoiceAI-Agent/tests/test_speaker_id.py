"""Voice ID ("only my voice"): profile, enrolment, the gate in the front-end and in barge-in."""

import threading
import wave
from pathlib import Path

import numpy as np
import pytest

from config.settings import load_settings
from pipeline.events import FinalText, PartialText, SpeechEnd, SpeechStart, TurnCommit
from pipeline.orchestrator import AudioFrontEnd
from tests.test_bargein import Frontend, ask, run_script
from tests.test_step1_5 import FakeSTT, VirtualMic, kinds, load_speech, silence
from voice.speaker_id import Enrollment, VoiceCheck, VoiceID, VoiceProfile
from voice.vad import SileroVAD

YOU = np.array([1.0, 0.0, 0.0], dtype=np.float32)
OTHER = np.array([0.1, 0.995, 0.0], dtype=np.float32)


class FakeEmbedder:
    name = "fake-model"

    def __init__(self, vector=YOU) -> None:
        self.vector = vector
        self.calls = 0

    def embed(self, audio):
        self.calls += 1
        return self.vector / np.linalg.norm(self.vector)


def enrolled(tmp_path: Path, embedder: FakeEmbedder, **kwargs) -> VoiceID:
    VoiceProfile("fake-model", YOU, 5, 20.0, "2026-12-15 12:00", [0.9]).save(tmp_path / "voice.json")
    return VoiceID(embedder, tmp_path / "voice.json", **kwargs)


# ---- profile + gate -------------------------------------------------------------------------

def test_without_a_profile_every_turn_passes(tmp_path) -> None:
    voice_id = VoiceID(FakeEmbedder(OTHER), tmp_path / "none.json")
    assert not voice_id.enrolled
    assert voice_id.check(np.ones(32_000, dtype=np.float32)) is None


def test_your_voice_passes_and_another_voice_does_not(tmp_path) -> None:
    embedder = FakeEmbedder()
    voice_id = enrolled(tmp_path, embedder, threshold=0.3)
    you = voice_id.check(np.ones(32_000, dtype=np.float32))
    assert you.ok and you.score == pytest.approx(1.0) and you.seconds == 2.0
    embedder.vector = OTHER
    other = voice_id.check(np.ones(32_000, dtype=np.float32))
    assert not other.ok and other.describe() == "not your voice (0.10)"


def test_a_short_turn_gets_the_lower_bar(tmp_path) -> None:
    embedder = FakeEmbedder(np.array([0.2, 0.98, 0.0], dtype=np.float32))  # score 0.2
    voice_id = enrolled(tmp_path, embedder, threshold=0.3, short_s=1.0, short_threshold=0.15)
    assert voice_id.check(np.ones(8_000, dtype=np.float32)).ok  # "Stop." (0.5 s)
    assert not voice_id.check(np.ones(32_000, dtype=np.float32)).ok


def test_profile_round_trip_and_forget(tmp_path) -> None:
    path = tmp_path / "sub" / "voice.json"
    VoiceProfile("fake-model", YOU * 3, 4, 16.04, "now", [0.91234]).save(path)
    loaded = VoiceProfile.load(path)
    assert loaded.clips == 4 and loaded.seconds == 16.0 and np.linalg.norm(loaded.embedding) == pytest.approx(1)
    voice_id = VoiceID(FakeEmbedder(), path)
    assert voice_id.enrolled
    voice_id.forget()
    assert not voice_id.enrolled and not path.exists()


def test_a_profile_from_another_model_or_a_broken_file_is_ignored(tmp_path) -> None:
    VoiceProfile("other-model", YOU, 4, 16.0, "now", []).save(tmp_path / "voice.json")
    assert not VoiceID(FakeEmbedder(), tmp_path / "voice.json").enrolled
    (tmp_path / "voice.json").write_text("{not json", encoding="utf-8")
    assert VoiceProfile.load(tmp_path / "voice.json") is None


def test_enrollment_needs_enough_clips_and_speech_and_skips_short_ones(tmp_path) -> None:
    enrollment = Enrollment(FakeEmbedder(), min_seconds=10.0, min_clips=3, min_clip_s=1.0)
    assert not enrollment.add(np.ones(8_000, dtype=np.float32))  # 0.5 s: too short
    for _ in range(3):
        assert enrollment.add(np.ones(48_000, dtype=np.float32))  # 3 s each
    assert not enrollment.done and enrollment.progress == pytest.approx(0.9)
    enrollment.add(np.ones(48_000, dtype=np.float32))
    assert enrollment.done
    profile = enrollment.profile()
    assert profile.clips == 4 and profile.seconds == 12.0 and profile.model == "fake-model"
    voice_id = VoiceID(FakeEmbedder(), tmp_path / "voice.json")
    voice_id.set_profile(profile)
    assert VoiceID(FakeEmbedder(), tmp_path / "voice.json").enrolled  # saved to disk


# ---- the front-end ignores other people -----------------------------------------------------

def run_frontend(voice_id, paused: bool = False):
    events, ignored, tapped = [], [], []
    mic = VirtualMic()
    mic.say(np.concatenate([silence(0.5), load_speech(), silence(1.5)]))
    mic.limit_s = 5.0
    frontend = AudioFrontEnd(mic, SileroVAD(), FakeSTT(["what time is it"]), emit=events.append,
                             join_window_ms=700, on_ignored=lambda text, why: ignored.append(why),
                             voice_id=voice_id)
    frontend.voice_id_paused = paused
    frontend.audio_tap = lambda audio, text: tapped.append((len(audio), text))
    thread = threading.Thread(target=frontend._run, daemon=True)
    thread.start()
    while mic.samples / 16_000 < 4.5:
        threading.Event().wait(0.01)
    frontend._stop.set()
    thread.join(2)
    return events, ignored, tapped


def test_someone_else_talking_is_not_answered(tmp_path) -> None:
    events, ignored, tapped = run_frontend(enrolled(tmp_path, FakeEmbedder(OTHER)))
    assert "TurnCommit" not in kinds(events)
    assert ignored == ["not your voice (0.10)"]
    final = next(e for e in events if isinstance(e, FinalText))
    assert final.voice is not None and not final.voice.ok
    assert not tapped


def test_your_voice_is_answered_and_tapped(tmp_path) -> None:
    events, ignored, tapped = run_frontend(enrolled(tmp_path, FakeEmbedder(YOU)))
    assert kinds(events)[-1] == "TurnCommit" and not ignored
    assert tapped and tapped[0][1] == "what time is it" and tapped[0][0] > 16_000


def test_while_enrolling_everyone_passes(tmp_path) -> None:
    embedder = FakeEmbedder(OTHER)
    events, ignored, _ = run_frontend(enrolled(tmp_path, embedder), paused=True)
    assert "TurnCommit" in kinds(events) and not ignored and embedder.calls == 0


def test_a_failing_voice_check_lets_the_turn_through(tmp_path) -> None:
    class Broken(FakeEmbedder):
        def embed(self, audio):
            raise RuntimeError("onnx went away")

    events, ignored, _ = run_frontend(enrolled(tmp_path, Broken()))
    assert "TurnCommit" in kinds(events) and not ignored


# ---- barge-in: Nexa pauses, listens, and only you stop the answer ---------------------------

def test_another_voice_pauses_then_the_answer_continues() -> None:
    script = ask("Tell me a story.") + [
        (1.0, lambda t: SpeechStart(t)), (0.4, lambda t: SpeechEnd(t)),
        (0.0, lambda t: FinalText("Hand me the keys.", t, 1.0, "w", VoiceCheck(0.05, False, 0.4, 0.25)))]
    orch, llm, _player = run_script(script, 7)
    stats = orch.barge_stats
    assert stats.pauses == 1 and stats.interrupts == 0 and stats.resumes == {"not your voice": 1}
    assert len(llm.requests) == 1 and not orch.turns[0].interrupted  # your answer was finished


def test_long_speech_from_another_voice_resumes_instead_of_interrupting(monkeypatch) -> None:
    monkeypatch.setattr(Frontend, "voice_check", lambda self: VoiceCheck(0.02, False, 1.2, 0.25), raising=False)
    script = ask("Tell me a story.") + [
        (1.2, lambda t: SpeechStart(t)), (0.3, lambda t: PartialText("so then he said that")),
        (1.5, lambda t: SpeechEnd(t))]
    orch, llm, _player = run_script(script, 8)
    assert orch.barge_stats.interrupts == 0 and orch.barge_stats.resumes == {"not your voice": 1}
    assert len(llm.requests) == 1 and not orch.turns[0].interrupted


def test_your_long_speech_still_interrupts(monkeypatch) -> None:
    monkeypatch.setattr(Frontend, "voice_check", lambda self: VoiceCheck(0.8, True, 1.2, 0.25), raising=False)
    script = ask("Tell me a story.") + [
        (1.2, lambda t: SpeechStart(t)), (0.3, lambda t: PartialText("wait what is the")),
        (1.5, lambda t: SpeechEnd(t))]
    orch, _llm, _player = run_script(script, 8)
    assert orch.barge_stats.interrupts == 1


def test_without_a_profile_interruptions_are_unchanged() -> None:
    script = ask("Tell me a story.") + [
        (1.2, lambda t: SpeechStart(t)), (0.3, lambda t: PartialText("wait what is the")),
        (1.5, lambda t: SpeechEnd(t))]
    orch, _llm, _player = run_script(script, 8)  # the test front-end has no voice_check
    assert orch.barge_stats.interrupts == 1


# ---- the real model (skipped when it isn't downloaded) --------------------------------------

MODEL = load_settings().voice_id_model


@pytest.mark.skipif(not MODEL.is_file(), reason="speaker model not downloaded")
def test_real_model_gives_unit_vectors_and_knows_the_same_voice() -> None:
    from voice.speaker_id import SpeakerEmbedder

    embedder = SpeakerEmbedder(MODEL)
    speech = load_speech()
    half = len(speech) // 2
    a, b = embedder.embed(speech[:half]), embedder.embed(speech[half:])
    assert a.shape == (192,) and np.linalg.norm(a) == pytest.approx(1, abs=1e-4)
    rng = np.random.default_rng(0)
    noise = embedder.embed((rng.standard_normal(half) * 0.05).astype(np.float32))
    assert a @ b > 0.3 and a @ noise < 0.1  # two ~1 s halves of one speaker (0.41) vs noise (-0.07)
    assert embedder.embed(np.zeros(100, dtype=np.float32)).shape == (192,)  # tiny input: no crash


def test_settings_point_at_a_git_ignored_profile() -> None:
    settings = load_settings()
    assert settings.voice_id_profile.name == "voice_profile.json"
    ignore = (Path(__file__).parents[1] / ".gitignore").read_text(encoding="utf-8")
    assert "config/voice_profile.json" in ignore
    _ = (wave, SpeechEnd, SpeechStart, TurnCommit)  # imported for readers of the scripts above
