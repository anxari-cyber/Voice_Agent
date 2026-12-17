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

def run_frontend(voice_id, paused: bool = False, min_speech_ms: int = 350):
    events, ignored, tapped = [], [], []
    mic = VirtualMic()
    mic.say(np.concatenate([silence(0.5), load_speech(), silence(1.5)]))
    mic.limit_s = 5.0
    frontend = AudioFrontEnd(mic, SileroVAD(), FakeSTT(["what time is it"]), emit=events.append,
                             join_window_ms=700, on_ignored=lambda text, why: ignored.append(why),
                             voice_id=voice_id, min_speech_ms=min_speech_ms)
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


# A word shorter than min_speech_ms ("Hello?", live 0.25-0.35 s): the test speech counts as
# "short" with min_speech_ms set above its length.
SHORT = 60_000


def test_a_short_word_in_your_voice_is_answered(tmp_path) -> None:
    events, ignored, _ = run_frontend(enrolled(tmp_path, FakeEmbedder(YOU)), min_speech_ms=SHORT)
    assert kinds(events)[-1] == "TurnCommit" and not ignored
    final = next(e for e in events if isinstance(e, FinalText))
    assert final.voice is not None and final.voice.ok  # barge-in sees it is you too


def test_a_short_word_from_someone_else_is_ignored(tmp_path) -> None:
    events, ignored, _ = run_frontend(enrolled(tmp_path, FakeEmbedder(OTHER)), min_speech_ms=SHORT)
    assert "TurnCommit" not in kinds(events) and ignored == ["too short (" + ignored[0].split("(")[1]]
    final = next(e for e in events if isinstance(e, FinalText))
    assert final.voice is not None and not final.voice.ok  # barge-in resumes: not your voice


def test_a_short_word_needs_the_stricter_short_word_bar(tmp_path) -> None:
    unsure = np.array([0.42, (1 - 0.42 ** 2) ** 0.5, 0.0], dtype=np.float32)  # 0.42: passes 0.40, not 0.45
    events, ignored, _ = run_frontend(enrolled(tmp_path, FakeEmbedder(unsure), short_threshold=0.40),
                                      min_speech_ms=SHORT)
    assert "TurnCommit" not in kinds(events) and ignored[0].startswith("too short")


def test_without_a_profile_a_short_word_is_still_noise(tmp_path) -> None:
    events, ignored, _ = run_frontend(VoiceID(FakeEmbedder(YOU), tmp_path / "none.json"), min_speech_ms=SHORT)
    assert "TurnCommit" not in kinds(events) and ignored[0].startswith("too short")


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


# ---- who spoke when: a turn split by voice (VoiceID.split / AudioFrontEnd.voice_turn) ---------

class MixEmbedder:
    """Audio at amplitude 0.1 is you, 0.3 someone else. A window with both scores in between,
    by share (as measured: 0.56 you, 0.29 them -> 0.41 for a window across the change)."""

    name = "fake-model"

    def embed(self, audio):
        a = np.abs(np.asarray(audio))
        me, other = float(np.sum(np.isclose(a, 0.1))), float(np.sum(np.isclose(a, 0.3)))
        score = (me * 0.9 + other * 0.1) / max(1.0, me + other)  # cosine with YOU
        return np.array([score, np.sqrt(1 - score ** 2), 0.0], dtype=np.float32)


def speech(*parts):  # ("me" | "other" | "-", seconds), ...
    level = {"me": 0.1, "other": 0.3, "-": 0.0}
    return np.concatenate([np.full(int(s * 16_000), level[who], dtype=np.float32) for who, s in parts])


def test_split_finds_who_spoke_when(tmp_path) -> None:
    voice_id = enrolled(tmp_path, MixEmbedder())
    only_you = voice_id.split(speech(("me", 3.0)))
    assert only_you.mine == 3.0 and only_you.other == 0 and only_you.keep is None
    only_them = voice_id.split(speech(("other", 3.0)))
    assert only_them.mine == 0 and only_them.other == 3.0
    mixed = voice_id.split(speech(("me", 2.0), ("other", 3.0)))
    assert mixed.mixed and 1.5 <= mixed.mine <= 2.0 and mixed.other >= 2.5
    assert np.all(mixed.keep[: 24_000] == 0.1) and np.all(mixed.keep[-24_000:] == 0.0)  # they're silenced
    assert voice_id.split(speech(("me", 0.5))) is None  # too short: the whole-turn check decides


class OneEngine:
    def __init__(self, text: str) -> None:
        self.text, self.calls = text, []

    def transcribe(self, audio):
        self.calls.append(audio)
        return self.text


def front(tmp_path, engine_text="Hello, can you hear me?"):
    fe = AudioFrontEnd.__new__(AudioFrontEnd)
    fe.voice_id = enrolled(tmp_path, MixEmbedder(), threshold=0.45)
    fe.voice_id_paused = False
    fe.split_threshold, fe.split_min_mine_s = 0.42, 1.0
    fe.stt = type("S", (), {"final_engine": OneEngine(engine_text)})()
    return fe


def test_your_question_with_a_friend_talking_after_it_is_kept_without_their_words(tmp_path) -> None:
    fe = front(tmp_path)
    verdict, split, text = fe.voice_turn(speech(("me", 1.5), ("other", 3.0)), "Hello, can you hear me? Hello, Ninal Kagaro.")
    assert verdict.ok and split.mixed and text == "Hello, can you hear me?"
    assert len(fe.stt.final_engine.calls) == 1


def test_a_friend_alone_is_ignored_and_your_turn_alone_is_not_retranscribed(tmp_path) -> None:
    fe = front(tmp_path)
    verdict, _, text = fe.voice_turn(speech(("other", 3.0)), "So we are going.")
    assert not verdict.ok and text is None
    verdict, _, text = fe.voice_turn(speech(("me", 3.0)), "Tell me a story.")
    assert verdict.ok and text is None and fe.stt.final_engine.calls == []


def test_a_stray_half_second_that_looks_like_you_does_not_let_a_friend_through(tmp_path) -> None:
    fe = front(tmp_path)
    verdict, split, _ = fe.voice_turn(speech(("other", 2.0), ("me", 0.5), ("other", 2.0)), "blah")
    assert split.mine < 1.0 and not verdict.ok


def test_nothing_left_after_cutting_keeps_the_turn_only_if_it_was_mostly_you(tmp_path) -> None:
    fe = front(tmp_path, engine_text="")
    verdict, _, text = fe.voice_turn(speech(("me", 3.0), ("other", 1.0)), "In the video, can you make it?")
    assert verdict.ok and text is None  # the original transcript stays
    verdict, _, _ = fe.voice_turn(speech(("me", 1.0), ("other", 3.0)), "whatever")
    assert not verdict.ok


class EdgeEmbedder:
    """Closer to the live headset: you are loud (0.3) and score ~0.51 only on a window that's
    all you; a window half you scores 0.31 (live 14:49: 0.45-0.51 core, 0.31 at the edges).
    A friend across the room is quiet (0.03) and scores 0.1. Quiet audio at 0.031 is noise
    that happens to score like you (live 14:48: one 0.47 window at -57 dB)."""

    name = "fake-model"

    def embed(self, audio):
        a = np.abs(np.asarray(audio))
        share = float(np.mean(np.isclose(a, 0.3) | np.isclose(a, 0.031)))
        score = 0.51 if share >= 0.9 else 0.45 if share >= 0.6 else 0.31 if share >= 0.4 else 0.1
        return np.array([score, np.sqrt(1 - score ** 2), 0.0], dtype=np.float32)


def parts(*segments):  # ("me" loud | "friend" quiet | "odd" quiet but scores like you | "-", seconds)
    level = {"me": 0.3, "friend": 0.03, "odd": 0.031, "-": 0.0}
    return np.concatenate([np.full(int(s * 16_000), level[w], dtype=np.float32) for w, s in segments])


def test_the_edges_of_your_words_count_as_yours(tmp_path) -> None:
    voice_id = enrolled(tmp_path, EdgeEmbedder())
    split = voice_id.split(parts(("friend", 2.0), ("me", 1.5), ("-", 1.0)))
    assert split.mine == 1.5 and split.labels[3] == "other"  # your 1.5 s, not only its middle 0.5 s
    assert np.all(split.keep[32_000:56_000] == 0.3) and np.all(split.keep[:24_000] == 0.0)
    fe = front(tmp_path)
    fe.voice_id = voice_id
    verdict, _, text = fe.voice_turn(parts(("friend", 2.0), ("me", 1.5), ("-", 1.0)), "Yeah isn't it what can you do")
    assert verdict.ok and text == "Hello, can you hear me?"  # answered, re-read without the friend


def test_a_quiet_stretch_that_scores_like_you_does_not_grow(tmp_path) -> None:
    voice_id = enrolled(tmp_path, EdgeEmbedder())
    split = voice_id.split(parts(("me", 1.0), ("friend", 2.0), ("odd", 1.5), ("friend", 2.0)))
    odd = split.labels[6:9]
    assert odd.count("me") <= 1  # only its middle, as before: too little to answer a friend's turn


# ---- a friend's words, then yours right after: two turns, not one -----------------------------

class LoudIsYou:
    """You are loud (at the mic), the friend quiet: judged by the loudest sample."""

    name = "fake-model"

    def __init__(self, loud: float) -> None:
        self.loud = loud

    def embed(self, audio):
        vector = YOU if np.max(np.abs(audio), initial=0.0) >= self.loud else OTHER
        return vector / np.linalg.norm(vector)


class KeepingSTT(FakeSTT):
    """FakeSTT that keeps the utterance audio (pre-roll, blocks, the gap), like StreamingSTT."""

    def start(self, pre_roll=None):
        super().start(pre_roll)
        self.kept = [] if pre_roll is None else [np.asarray(pre_roll)]

    def resume(self, gap=None):
        super().resume(gap)
        if gap is not None:
            self.kept.append(np.asarray(gap))

    def feed(self, block):
        super().feed(block)
        self.kept.append(np.asarray(block))

    def audio(self):
        return np.concatenate(self.kept) if self.kept else np.zeros(0, dtype=np.float32)


def run_two_segments(tmp_path, first_scale: float, second_scale: float):
    speech = load_speech()
    peak = float(np.max(np.abs(speech)))
    audio = np.concatenate([silence(0.5), speech * first_scale, silence(0.2), speech * second_scale,
                            silence(1.5)])
    mic = VirtualMic()
    mic.say(audio)
    mic.limit_s = len(audio) / 16_000
    events, ignored = [], []
    stt = KeepingSTT(["what can you do"])
    voice_id = enrolled(tmp_path, LoudIsYou(0.35 * peak))
    frontend = AudioFrontEnd(mic, SileroVAD(), stt, emit=events.append, join_window_ms=700,
                             on_ignored=lambda text, why: ignored.append(why), voice_id=voice_id)
    thread = threading.Thread(target=frontend._run, daemon=True)
    thread.start()
    while mic.samples / 16_000 < mic.limit_s:
        threading.Event().wait(0.01)
    frontend._stop.set()
    thread.join(2)
    return kinds(events), ignored, stt.calls


def test_your_words_right_after_a_friend_are_a_new_turn(tmp_path) -> None:
    names, ignored, calls = run_two_segments(tmp_path, 0.3, 1.0)
    assert calls == ["start", "finish", "start", "finish"]  # not glued: start again, no resume
    assert "TurnReopen" not in names and names.count("TurnCommit") == 1
    assert ignored == ["not your voice (0.10)"]  # the friend's part


def test_your_own_short_pause_still_joins_one_turn(tmp_path) -> None:
    names, ignored, calls = run_two_segments(tmp_path, 1.0, 1.0)
    assert calls == ["start", "finish", "resume", "finish"] and not ignored
    assert "TurnReopen" in names and names.count("TurnCommit") == 1


# ---- your voice, but no English words (Urdu): the notice -------------------------------------

def run_no_words(tmp_path, embedder, reply="Sorry, I only understand English.", times=1):
    speech = load_speech()
    mic = VirtualMic()
    for _ in range(times):
        mic.say(np.concatenate([silence(0.5), speech, silence(1.5)]))
    mic.limit_s = times * (len(speech) / 16_000 + 2.0) + 1.0
    events, ignored = [], []
    frontend = AudioFrontEnd(mic, SileroVAD(), KeepingSTT([""]), emit=events.append, join_window_ms=700,
                             on_ignored=lambda text, why: ignored.append(why),
                             voice_id=enrolled(tmp_path, embedder), bargein=True)  # keeps listening
    frontend.not_english_reply, frontend.not_english_min_s = reply, 1.0
    thread = threading.Thread(target=frontend._run, daemon=True)
    thread.start()
    while mic.samples / 16_000 < mic.limit_s:
        threading.Event().wait(0.01)
    frontend._stop.set()
    thread.join(2)
    return [e for e in events if isinstance(e, TurnCommit)], ignored


def test_your_voice_with_no_english_words_gets_the_notice_once(tmp_path) -> None:
    commits, ignored = run_no_words(tmp_path, FakeEmbedder(YOU), times=2)
    assert len(commits) == 1 and commits[0].text == "" and commits[0].reply.startswith("Sorry")
    assert ignored == ["no words recognised"]  # the second time, within 30 s: silent


def test_someone_else_with_no_words_and_the_notice_off_stay_silent(tmp_path) -> None:
    commits, ignored = run_no_words(tmp_path, FakeEmbedder(OTHER))
    assert commits == [] and ignored == ["no words recognised"]
    commits, ignored = run_no_words(tmp_path, FakeEmbedder(YOU), reply="")
    assert commits == [] and ignored == ["no words recognised"]
