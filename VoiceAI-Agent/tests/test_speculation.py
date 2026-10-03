"""Plan B2 + A4: speculation (audio held until commit, cancelled on reopen) and Smart Turn waits."""

import asyncio
import threading
import time

import numpy as np

from agent.llm import Delta
from agent.memory import Memory
from agent.prompt import PromptBuilder
from pipeline.events import SoftEnd, TurnCommit, TurnReopen
from pipeline.gate import AudioGate
from pipeline.orchestrator import AudioFrontEnd, Orchestrator
from tests.test_step1_5 import FakeSTT, FakeTTS, VirtualMic, kinds, load_speech, silence
from voice.vad import SileroVAD

# ---- the gate ---------------------------------------------------------------------------------

class Collect:
    def __init__(self) -> None:
        self.chunks: list[np.ndarray] = []

    def play(self, audio):
        self.chunks.append(audio)


def test_gate_holds_audio_until_release_and_keeps_order() -> None:
    sink = Collect()
    gate = AudioGate(sink)
    gate.play(np.array([1.0]))
    gate.play(np.array([2.0]))
    assert sink.chunks == [] and gate.held_samples == 2
    gate.release()
    gate.play(np.array([3.0]))
    assert [c[0] for c in sink.chunks] == [1.0, 2.0, 3.0]
    assert gate.decided.is_set()


def test_discarded_gate_never_plays() -> None:
    sink = Collect()
    gate = AudioGate(sink)
    gate.play(np.array([1.0]))
    gate.discard()
    gate.release()  # too late: stays discarded
    gate.play(np.array([2.0]))
    assert sink.chunks == [] and gate.discarded and not gate.released


# ---- the front-end with Smart Turn ------------------------------------------------------------

class FakeTurn:
    def __init__(self, complete: bool) -> None:
        self.complete = complete

    def is_complete(self, audio):
        return self.complete, 0.99 if self.complete else 0.05


def run_frontend(detector, audio, join_ms=400, max_wait_ms=1600):
    mic = VirtualMic()
    mic.say(audio)
    mic.limit_s = len(audio) / 16_000
    events: list = []
    stamps: list = []

    def emit(event):
        events.append(event)
        stamps.append(mic.samples / 16_000)  # stream time when the event came out

    frontend = AudioFrontEnd(mic, SileroVAD(), FakeSTT(["a whole sentence here"]), emit=emit,
                             join_window_ms=join_ms, turn_detector=detector, max_wait_ms=max_wait_ms)
    thread = threading.Thread(target=frontend._run, daemon=True)
    thread.start()
    while mic.samples / 16_000 < mic.limit_s:
        time.sleep(0.01)
    frontend._stop.set()
    thread.join(2)
    return events, stamps


def test_complete_sentence_commits_after_the_join_window() -> None:
    audio = np.concatenate([silence(0.5), load_speech(), silence(2.5)])
    events, stamps = run_frontend(FakeTurn(True), audio, join_ms=400)
    soft = next(i for i, e in enumerate(events) if isinstance(e, SoftEnd))
    commit = next(i for i, e in enumerate(events) if isinstance(e, TurnCommit))
    assert events[soft].complete is True and events[soft].speculate
    assert stamps[commit] - events[commit].speech_end < 5  # sanity
    assert 0.15 <= stamps[commit] - stamps[soft] <= 0.45  # ~400 ms after speech end (VAD needs ~200)


def test_unfinished_sentence_waits_for_the_cap() -> None:
    audio = np.concatenate([silence(0.5), load_speech(), silence(2.5)])
    events, stamps = run_frontend(FakeTurn(False), audio, join_ms=400, max_wait_ms=1600)
    soft = next(i for i, e in enumerate(events) if isinstance(e, SoftEnd))
    commit = next(i for i, e in enumerate(events) if isinstance(e, TurnCommit))
    assert events[soft].complete is False
    assert 1.2 <= stamps[commit] - stamps[soft] <= 1.6  # 1.6 s after speech end


def test_continuing_after_an_unfinished_pause_reopens_the_turn() -> None:
    speech = load_speech()
    audio = np.concatenate([silence(0.5), speech, silence(0.9), speech, silence(2.5)])
    events, _ = run_frontend(FakeTurn(False), audio, join_ms=400, max_wait_ms=1600)
    names = kinds(events)
    assert names.count("TurnCommit") == 1 and "TurnReopen" in names
    assert names.index("TurnReopen") < names.index("TurnCommit")


# ---- the orchestrator: speculation ------------------------------------------------------------

class SlowStream:
    def __init__(self, words: int = 30) -> None:
        self.words = words
        self.cancelled = threading.Event()
        self.stats: dict = {}
        self.retries = 0

    def __iter__(self):
        for i in range(self.words):
            if self.cancelled.is_set():
                return
            yield Delta(content=f"word{i}. ")
            time.sleep(0.005)
        yield Delta(done=True)

    def cancel(self):
        self.cancelled.set()


class CountingLLM:
    def __init__(self) -> None:
        self.streams: list[SlowStream] = []
        self.prompts: list[str] = []

    def stream(self, messages, tools=None):
        self.prompts.append(messages[-1]["content"])  # what the model was asked
        self.streams.append(SlowStream())
        return self.streams[-1]

    def cancel(self):
        for s in self.streams:
            s.cancel()


class TimedPlayer:
    def __init__(self) -> None:
        self.on_event = None
        self.played_samples = 0
        self.first_play = None

    def play(self, audio):
        if self.first_play is None:
            self.first_play = time.perf_counter()
            if self.on_event:
                self.on_event("playback_start", self.first_play)
        self.played_samples += len(audio)

    def begin_utterance(self): pass
    def end_utterance(self): pass
    def reset_counter(self): self.played_samples = 0
    def wait_until_done(self): pass
    def stop(self): pass


class ScriptedFrontend:
    """Emits a scripted list of (delay_s, event) from its own thread, like the real front-end."""

    def __init__(self, script) -> None:
        self.script = script
        self.emit = None
        self.muted = False
        self.resumed = 0

    def start(self):
        def run():
            for delay, event in self.script:
                time.sleep(delay)
                self.emit(event)
        threading.Thread(target=run, daemon=True).start()

    def stop(self): pass
    def resume_listening(self): self.resumed += 1


class QuietUI:
    def state(self, name): pass
    def user_partial(self, text): pass
    def user_final(self, text): pass
    def agent_start(self): pass
    def agent_delta(self, text): pass
    def turn_done(self, stats): pass


def make(script):
    llm, player = CountingLLM(), TimedPlayer()
    orch = Orchestrator(ScriptedFrontend(script), llm, PromptBuilder("Be brief.", 4096, 200), Memory(),
                        FakeTTS(), player, ui=QuietUI())
    return orch, llm, player


def test_speculative_audio_plays_only_after_commit() -> None:
    t0 = time.perf_counter()
    script = [(0.0, SoftEnd("hello there", t0, t0, True, True, 0.99)),
              (0.4, TurnCommit("hello there", t0, t0, 0.0))]
    orch, llm, player = make(script)
    turns = asyncio.run(asyncio.wait_for(orch.run(max_turns=1), 10))
    commit_at = t0 + 0.4
    orch.close()
    assert len(turns) == 1 and turns[0].speculative
    assert len(llm.streams) == 1  # the speculative request was reused, not repeated
    assert player.first_play is not None and player.first_play >= commit_at - 0.02  # never before commit
    assert orch.memory.turns[0].content == "hello there"


def test_reopen_cancels_the_speculation_and_nothing_is_played_or_remembered() -> None:
    t0 = time.perf_counter()
    script = [(0.0, SoftEnd("hello", t0, t0, True, False, 0.1)),
              (0.2, TurnReopen(t0 + 0.2)),
              (0.1, SoftEnd("hello there friend", t0, t0, True, True, 0.99)),
              (0.3, TurnCommit("hello there friend", t0, t0, 0.0))]
    orch, llm, _player = make(script)
    turns = asyncio.run(asyncio.wait_for(orch.run(max_turns=1), 10))
    orch.close()
    assert len(llm.streams) == 2 and llm.streams[0].cancelled.is_set()
    assert orch.spec_started == 2 and orch.spec_cancelled == 1
    assert [t.user_text for t in turns] == ["hello there friend"]
    assert orch.memory.messages(10_000)[0]["content"] == "hello there friend"  # not "hello"


def test_ignored_turns_are_not_speculated() -> None:
    t0 = time.perf_counter()
    script = [(0.0, SoftEnd("mm-hmm", t0, t0, False)), (0.3, TurnCommit("", t0, t0, 0.0))]
    orch, llm, _ = make(script)

    async def go():
        task = asyncio.create_task(orch.run())
        await asyncio.sleep(0.8)
        orch._stop.set()
        await task

    asyncio.run(go())
    orch.close()
    assert llm.streams == [] and orch.spec_started == 0
