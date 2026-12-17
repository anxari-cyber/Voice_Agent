"""Plan 1b steps 3 + 4: echo cancellation, barge-in, backchannels, protected segments."""

import asyncio
import threading
import time

import numpy as np
import pytest

from agent.llm import Delta
from agent.memory import Memory
from agent.prompt import PromptBuilder
from pipeline.bargein import classify, echo_similarity, is_backchannel, is_protected
from pipeline.events import FinalText, PartialText, SoftEnd, SpeechEnd, SpeechStart, TurnCommit
from pipeline.orchestrator import Orchestrator
from voice.playback import Player

# ---- decisions --------------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["Yeah.", "Okay.", "Mm-hmm.", "Uh-huh.", "Right.", "Yeah, yeah.", "Got it.", "I see."])
def test_backchannels_resume(text: str) -> None:
    assert is_backchannel(text)
    assert classify(text, 0.5, "Tea was first drunk in China.")[0] == "resume"


@pytest.mark.parametrize("text, speech_s", [("", 0.3), ("Uh", 0.2), ("Hmm.", 0.4), ("", 0.01)])
def test_coughs_and_clicks_resume(text: str, speech_s: float) -> None:
    assert classify(text, speech_s, "Tea was first drunk in China.")[0] == "resume"


@pytest.mark.parametrize("text, speech_s", [("No.", 0.3), ("Stop.", 0.25), ("Wait.", 0.3), ("Cancel that.", 0.6),
                                             ("Actually", 0.12),
                                             ("What is the capital of France?", 1.4), ("No, I mean green tea.", 1.1)])
def test_real_interruptions(text: str, speech_s: float) -> None:
    assert classify(text, speech_s, "Tea was first drunk in China.")[0] == "interrupt"


def test_own_voice_is_recognised_as_echo() -> None:
    agent = "Tea was first drunk in China thousands of years ago, and later it spread to Japan."
    assert echo_similarity("later it spread to Japan", agent) > 0.8
    assert classify("it spread to Japan.", 1.0, agent) == ("resume", "echo")
    assert echo_similarity("what is the capital of France", agent) < 0.4


def test_protected_clauses() -> None:
    assert is_protected("The account number is 4012 8888 8888 1881.")
    assert is_protected("Call me on 0300 2992469.")
    assert is_protected("My email is nehal@example.com.")
    assert is_protected("Your IBAN is PK36 SCBL 0000 0011 2345 6702.")
    assert not is_protected("Tea was first drunk in China.")
    assert not is_protected("It costs 250 rupees.")


# ---- the player -------------------------------------------------------------------------------


def pull(player: Player, blocks: int = 1) -> np.ndarray:
    out = []
    for _ in range(blocks):
        buffer = np.zeros((480, 1), dtype=np.float32)
        player._callback(buffer, 480, None, None)
        out.append(buffer[:, 0].copy())
    return np.concatenate(out)


def test_pause_keeps_the_queue_and_resume_goes_on() -> None:
    player = Player(sample_rate=24_000)
    events = []
    player.on_event = lambda name, at: events.append(name)
    player.play(np.ones(4800, dtype=np.float32))
    assert pull(player).max() == 1.0
    assert player.pause() and pull(player).max() == 0.0 and player.is_playing  # silent, not dropped
    assert player.played_samples == 480 and "playback_paused" in events
    player.resume()
    assert pull(player).max() == 1.0 and player.played_samples == 960


def test_protected_audio_is_finished_before_a_pause_or_stop() -> None:
    player = Player(sample_rate=24_000)
    player.play(np.full(960, 0.5, dtype=np.float32), protected=True)
    player.play(np.ones(4800, dtype=np.float32))
    assert pull(player).max() == 0.5  # the protected chunk is playing
    assert not player.pause()  # deferred
    assert pull(player).max() == 0.5  # ... it plays to its end
    assert pull(player).max() == 0.0 and player.paused  # then the pause takes effect
    player.resume()
    assert pull(player).max() == 1.0
    player2 = Player(sample_rate=24_000)
    player2.play(np.full(960, 0.5, dtype=np.float32), protected=True)
    player2.play(np.ones(4800, dtype=np.float32))
    pull(player2)
    player2.stop()  # stop keeps the protected run, drops the rest
    assert pull(player2).max() == 0.5 and pull(player2).max() == 0.0


def test_on_played_gets_the_exact_audio() -> None:
    player = Player(sample_rate=24_000)
    got = []
    player.on_played = lambda block, rate: got.append((block.copy(), rate))
    player.play(np.full(480, 0.25, dtype=np.float32))
    pull(player, 2)
    assert got[0][1] == 24_000 and got[0][0].max() == 0.25 and got[1][0].max() == 0.0


# ---- echo canceller ---------------------------------------------------------------------------


def test_echo_canceller_measures_the_delay_and_removes_the_echo() -> None:
    from voice.aec import EchoCanceller
    from voice.resample import StatefulResampler

    rng = np.random.default_rng(0)
    t = np.arange(16_000 * 8) / 16_000
    far16 = (0.2 * np.sin(2 * np.pi * 220 * t * (1 + 0.5 * np.sin(t))) * (rng.random(len(t)) > 0.3)).astype(np.float32)
    far24 = StatefulResampler(16_000, 24_000).process(far16)
    delay = 16 * 90  # 90 ms
    mic = np.concatenate([np.zeros(delay, np.float32), far16 * 0.8])[: len(far16)]
    aec = EchoCanceller(delay_hint_ms=20, warmup_s=1.0)
    out = []
    for k in range(0, len(far16) - 320, 320):
        aec.feed_reverse(far24[k * 3 // 2 : k * 3 // 2 + 480], 24_000)
        out.append(aec.process(mic[k : k + 320]))
    out = np.concatenate(out)
    assert aec.measured and abs(aec.delay_ms - 90) <= 3 and aec.warmed_up
    tail = slice(16_000 * 4, None)
    assert np.sqrt(np.mean(out[tail] ** 2)) < 0.2 * np.sqrt(np.mean(mic[tail] ** 2))  # > 14 dB less echo
    aec.reset()
    assert not aec.warmed_up


# ---- the orchestrator -------------------------------------------------------------------------


class ClockPlayer(Player):
    """The real Player on a fake 20 ms sound card clock."""

    def __init__(self) -> None:
        super().__init__(sample_rate=24_000)
        self._running = True

        class Stream:
            latency = 0.02

            def stop(self): ...
            def close(self): ...

        self._stream = Stream()
        threading.Thread(target=self._clock, daemon=True).start()

    def _clock(self) -> None:
        tick = time.perf_counter()
        while self._running:
            tick += 0.02
            time.sleep(max(0.0, tick - time.perf_counter()))
            self._callback(np.zeros((480, 1), dtype=np.float32), 480, None, None)


class WordStream:
    def __init__(self, words: int) -> None:
        self.words, self.cancelled, self.stats = words, threading.Event(), {}

    def __iter__(self):
        for i in range(self.words):
            if self.cancelled.is_set():
                return
            yield Delta(content=f"Word{i} is here. ")
            time.sleep(0.01)
        yield Delta(done=True)

    def cancel(self):
        self.cancelled.set()


class LLM:
    def __init__(self) -> None:
        self.streams, self.requests = [], []

    def stream(self, messages, tools=None):
        self.requests.append(list(messages))
        self.streams.append(WordStream(12))
        return self.streams[-1]

    def cancel(self): ...


class ToneTTS:
    """0.5 s of audio per clause, in 0.1 s chunks."""

    sample_rate = 24_000

    def synthesize_stream(self, text):
        for _ in range(5):
            yield np.full(2400, 0.1, dtype=np.float32)

    def cancel(self): ...


class Frontend:
    def __init__(self, script) -> None:
        self.script, self.emit, self.muted = script, None, False
        self.min_speech_s, self.bargein, self.dropped = 0.35, True, 0

    def start(self):
        def run():
            for delay, make in self.script:
                time.sleep(delay)
                self.emit(make(time.perf_counter()))
        threading.Thread(target=run, daemon=True).start()

    def stop(self): ...
    def resume_listening(self): ...
    def drop_turn(self): self.dropped += 1


class UI:
    def state(self, name): ...
    def user_partial(self, text): ...
    def user_final(self, text): ...
    def agent_start(self): ...
    def agent_delta(self, text): ...
    def turn_done(self, stats): ...


class VoiceFrontend(Frontend):
    """A front-end with an enrolled voice: voice_check answers from `scores` (one per call)."""

    def __init__(self, script, scores) -> None:
        super().__init__(script)
        self.voice_id = type("V", (), {"enrolled": True})()
        self.voice_id_paused = False
        self.scores, self.checks = list(scores), []

    def voice_check(self, audio=None):
        from voice.speaker_id import VoiceCheck

        score = self.scores.pop(0) if self.scores else 0.0
        self.checks.append((time.perf_counter(), score))
        return VoiceCheck(score, score >= 0.4, 1.0, 0.4)


def run_script(script, seconds: float, frontend=None):
    player = ClockPlayer()
    llm = LLM()
    orch = Orchestrator(frontend or Frontend(script), llm, PromptBuilder("Be brief.", 4096, 200), Memory(), ToneTTS(), player,
                        ui=UI(), bargein=True, backchannel_max_ms=500, vad_end_ms=200)

    async def go():
        task = asyncio.create_task(orch.run())
        await asyncio.sleep(seconds)
        orch._stop.set()
        await task

    asyncio.run(asyncio.wait_for(go(), seconds + 10))
    player._running = False
    orch.close()
    return orch, llm, player


def ask(text: str):
    return [(0.0, lambda t: SoftEnd(text, t, t, True, True, 0.99)), (0.05, lambda t: TurnCommit(text, t, t, t))]


def test_backchannel_pauses_then_resumes_and_is_not_answered() -> None:
    script = ask("Tell me a story.") + [
        (1.0, lambda t: SpeechStart(t)), (0.4, lambda t: SpeechEnd(t)), (0.0, lambda t: FinalText("Yeah.", t, 1.0, "w")),
        (0.0, lambda t: SoftEnd("Yeah.", t, t, False, True, 0.9)), (0.5, lambda t: TurnCommit("Yeah.", t, t, t))]
    orch, llm, _player = run_script(script, 9)
    stats = orch.barge_stats
    assert stats.pauses == 1 and stats.interrupts == 0 and stats.resumes == {"backchannel": 1}
    assert len(orch.turns) == 1 and not orch.turns[0].interrupted
    assert len(llm.requests) == 1  # "Yeah." was not answered
    assert stats.stop_ms and stats.stop_ms[0] < 60  # silent within a block or two of the speech start


def test_long_speech_interrupts_and_memory_keeps_only_what_was_heard() -> None:
    script = ask("Tell me a story.") + [
        (1.2, lambda t: SpeechStart(t)), (0.3, lambda t: PartialText("What is the")),
        (0.9, lambda t: SpeechEnd(t)), (0.0, lambda t: FinalText("What is the capital of France?", t, 1.0, "w")),
        (0.0, lambda t: SoftEnd("What is the capital of France?", t, t, True, True, 0.99)),
        (0.5, lambda t: TurnCommit("What is the capital of France?", t, t, t))]
    orch, llm, _player = run_script(script, 12)
    assert orch.barge_stats.interrupts == 1
    first, second = orch.turns[0], orch.turns[1]
    assert first.interrupted and not second.interrupted and second.user_text == "What is the capital of France?"
    heard = orch.memory.turns[1].content
    assert 0 < len(heard) < len(first.answer)  # only the part that played
    assert llm.streams[0].cancelled.is_set()


def test_interrupting_before_anything_was_heard_continues_the_turn() -> None:
    script = [(0.0, lambda t: TurnCommit("Run all the unit", t, t, t)),
              (0.02, lambda t: SpeechStart(t)), (0.4, lambda t: SpeechEnd(t)),
              (0.0, lambda t: FinalText("tests.", t, 1.0, "w")),
              (0.0, lambda t: SoftEnd("tests.", t, t, True, True, 0.99)), (0.5, lambda t: TurnCommit("tests.", t, t, t))]
    orch, _llm, _ = run_script(script, 8)
    assert orch.turns[-1].user_text == "Run all the unit tests."
    assert [t.content for t in orch.memory.turns if t.role == "user"] == ["Run all the unit tests."]


class SlowTTS:
    sample_rate = 24_000

    def __init__(self) -> None:
        self.cancelled = threading.Event()

    def synthesize_stream(self, text):
        self.cancelled.clear()
        for _ in range(5):
            if self.cancelled.is_set():
                return
            time.sleep(0.02)
            yield np.full(2400, 0.1, dtype=np.float32)

    def cancel(self):
        self.cancelled.set()


class Sink:
    def __init__(self) -> None:
        self.chunks = []

    def play(self, audio, protected=False):
        self.chunks.append((len(audio), protected))


def test_barge_in_lets_a_protected_clause_finish_but_drops_the_rest() -> None:
    from pipeline.tts_worker import TTSWorker

    sink = Sink()
    worker = TTSWorker(SlowTTS(), sink)
    worker.submit("The account number is 4012 8888 8888 1881.")
    worker.submit("Anything else?")
    time.sleep(0.05)  # the protected clause is being synthesised
    worker.cancel(keep_protected=True)
    assert worker.wait_idle(2)
    assert sink.chunks == [(2400, True)] * 5  # all of it, nothing of the next clause
    worker.submit("The account number is 4012 8888 8888 1881.")
    time.sleep(0.05)
    worker.cancel()  # a normal cancel (new turn) cuts it
    worker.wait_idle(2)
    assert len(sink.chunks) < 10
    worker.close()


def test_half_duplex_headset_is_detected_from_the_levels() -> None:
    from voice.aec import EchoCanceller

    rng = np.random.default_rng(1)
    called = []
    aec = EchoCanceller(half_duplex_db=-75, half_duplex_after_s=1.0, on_half_duplex=lambda: called.append(1))
    for k in range(300):  # 6 s: Nexa plays in the first half of every 2 s, the mic is muted then
        playing = (k // 50) % 2 == 0
        aec.feed_reverse(rng.standard_normal(480).astype(np.float32) * (0.1 if playing else 0.0), 24_000)
        mic = rng.standard_normal(320).astype(np.float32) * (1e-6 if playing else 0.01)
        aec.process(mic)
    assert aec.half_duplex and called == [1]
    full = EchoCanceller(half_duplex_db=-75, half_duplex_after_s=1.0)
    for k in range(300):  # a normal mic: level doesn't collapse while Nexa plays
        playing = (k // 50) % 2 == 0
        full.feed_reverse(rng.standard_normal(480).astype(np.float32) * (0.1 if playing else 0.0), 24_000)
        full.process(rng.standard_normal(320).astype(np.float32) * 0.01)
    assert not full.half_duplex


# ---- Voice ID first: other people's speech never pauses the answer ---------------------------

def voice(text_after: float, text: str):
    return [(text_after, lambda t: SpeechEnd(t)), (0.0, lambda t: FinalText(text, t, 1.0, "w"))]


def test_someone_else_talking_never_pauses_nexa() -> None:
    script = ask("Tell me a story.") + [(1.0, lambda t: SpeechStart(t)), (0.3, lambda t: PartialText("So we"))] \
        + voice(1.2, "So we are going to the market later.")
    fe = VoiceFrontend(script, [0.05])
    orch, llm, _ = run_script(script, 9, fe)
    stats = orch.barge_stats
    assert stats.pauses == 0 and stats.interrupts == 0 and stats.resumes == {"not your voice": 1}
    assert len(fe.checks) == 1  # clearly someone else after the first check
    assert len(orch.turns) == 1 and not orch.turns[0].interrupted and len(llm.requests) == 1


def test_an_unsure_voice_is_checked_again_and_still_doesnt_pause() -> None:
    script = ask("Tell me a story.") + [(1.0, lambda t: SpeechStart(t))] + voice(1.5, "I think we should go.")
    fe = VoiceFrontend(script, [0.3, 0.35])
    orch, _, _ = run_script(script, 9, fe)
    assert orch.barge_stats.pauses == 0 and orch.barge_stats.resumes == {"not your voice": 1}
    assert len(fe.checks) == 2


def test_your_voice_pauses_after_the_check_and_interrupts() -> None:
    script = ask("Tell me a story.") + [(1.2, lambda t: SpeechStart(t)), (0.3, lambda t: PartialText("What is the"))] \
        + voice(0.9, "What is the capital of France?") + [
        (0.0, lambda t: SoftEnd("What is the capital of France?", t, t, True, True, 0.99)),
        (0.5, lambda t: TurnCommit("What is the capital of France?", t, t, t))]
    fe = VoiceFrontend(script, [0.6, 0.6, 0.6])
    orch, _, _ = run_script(script, 12, fe)
    assert orch.barge_stats.pauses == 1 and orch.barge_stats.interrupts == 1
    assert orch.turns[0].interrupted and orch.turns[1].user_text == "What is the capital of France?"


def test_a_quick_stop_from_you_still_interrupts() -> None:
    from voice.speaker_id import VoiceCheck

    you = VoiceCheck(0.6, True, 0.3, 0.4)
    script = ask("Tell me a story.") + [(1.0, lambda t: SpeechStart(t)), (0.35, lambda t: SpeechEnd(t)),
                                        (0.0, lambda t: FinalText("Stop.", t, 1.0, "w", you))]
    fe = VoiceFrontend(script, [])
    orch, _, _ = run_script(script, 8, fe)
    assert orch.barge_stats.interrupts == 1 and fe.checks == []  # decided on the transcript


def test_without_a_voice_profile_any_speech_still_pauses_at_once() -> None:
    script = ask("Tell me a story.") + [(1.0, lambda t: SpeechStart(t))] + voice(0.4, "Yeah.")
    fe = VoiceFrontend(script, [])
    fe.voice_id.enrolled = False
    orch, _, _ = run_script(script, 8, fe)
    assert orch.barge_stats.pauses == 1


# ---- your voice, no English words: a fixed notice instead of silence ---------------------------

def test_a_not_english_notice_is_spoken_without_the_model_and_kept_out_of_memory() -> None:
    script = [(0.0, lambda t: SpeechStart(t)), (0.5, lambda t: SpeechEnd(t)),
              (0.0, lambda t: SoftEnd("", t, t, False)),
              (0.7, lambda t: TurnCommit("", t, t, t, reply="Sorry, I only understand English."))]
    orch, llm, _player = run_script(script, 4)
    assert llm.requests == []  # said as is: no model call
    assert len(orch.turns) == 1 and orch.turns[0].answer == "Sorry, I only understand English."
    assert orch.memory.turns == []  # a notice, not part of the conversation


def test_an_empty_turn_without_a_notice_is_still_ignored() -> None:
    script = [(0.0, lambda t: SpeechStart(t)), (0.5, lambda t: SpeechEnd(t)),
              (0.0, lambda t: SoftEnd("", t, t, False)), (0.7, lambda t: TurnCommit("", t, t, t))]
    orch, llm, _player = run_script(script, 3)
    assert llm.requests == [] and orch.turns == []
