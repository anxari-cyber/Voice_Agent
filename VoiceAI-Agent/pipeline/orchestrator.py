"""The end-to-end conversation loop (roadmap Step 1.5).

    source (mic) -> AudioFrontEnd thread: VAD -> streaming STT -> join window -> events
                                                                                  |
    Orchestrator (asyncio): LISTENING -> THINKING -> SPEAKING -> LISTENING   <----+
        on TurnCommit: LLM stream -> clause chunker -> TTS worker -> player   (executor thread)

- The audio front-end is the only real-time part. It runs in its own thread, never waits on the
  models (partials run in the STT's own worker), and hands events to asyncio with
  call_soon_threadsafe. Audio callbacks only touch queues.
- Turn-taking (plan B2 + A4): at the soft end (VAD silence + final transcript) Smart Turn judges
  whether the sentence is complete. Complete -> commit after `join_window`; incomplete -> commit
  after `max_wait` unless the user continues. Meanwhile the answer is already prepared
  (speculation): LLM + TTS run, but the audio is held in an AudioGate and released only on
  commit. If the user continues (reopen), the LLM stream, TTS and held audio are cancelled.
- The GPU is woken at speech_start and speech_end (amendment #11), while the user talks.
- No barge-in yet (Step 2.2): while the agent thinks and speaks the mic is not listened to, so
  its own voice can't start a turn. Listening resumes when the answer has finished playing.
"""

from __future__ import annotations

import asyncio
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from agent.llm import LLMError
from agent.memory import Memory
from agent.prompt import PromptBuilder
from metrics.latency import LatencyLog
from pipeline.chunker import ClauseChunker
from pipeline.entity import EntityState
from pipeline.entity import analyse as analyse_entity
from pipeline.events import (
    FinalText,
    PartialText,
    SoftEnd,
    SpeechEnd,
    SpeechStart,
    TurnCommit,
    TurnReopen,
)
from pipeline.gate import AudioGate, GateSwitch
from pipeline.tts_worker import TTSWorker
from pipeline.turn_filter import ignore_reason
from pipeline.turn_text import turn_complete

SAMPLE_RATE = 16_000


class AudioSource(Protocol):
    def read(self, timeout: float | None = None) -> tuple[float, np.ndarray]: ...


# ---------------------------------------------------------------------------------------------
# Audio front-end
# ---------------------------------------------------------------------------------------------

@dataclass
class _Pending:
    text: str
    speech_end: float
    final_ready: float
    speech_s: float = 0.0
    complete: bool | None = None  # Smart Turn verdict (None = not used)
    speculated: bool = False
    entity: EntityState = field(default_factory=EntityState)
    why: str = ""


class AudioFrontEnd:
    """Mic blocks in, turn events out. Runs in its own thread."""

    def __init__(self, source: AudioSource, vad, stt, emit: Callable[[object], None] | None = None,
                 pre_roll_ms: int = 500, join_window_ms: int = 700, latency: LatencyLog | None = None,
                 min_speech_ms: int = 350, on_ignored: Callable[[str, str], None] | None = None,
                 utterance_log=None, turn_detector=None, max_wait_ms: int = 1600,
                 entity_wait_ms: int = 1200, entity_max_ms: int = 1800):
        self.source = source
        self.vad = vad
        self.stt = stt
        self.emit = emit or (lambda event: None)
        self.pre_roll_blocks = max(1, pre_roll_ms // 20)
        self.join_window = join_window_ms / 1000
        self.latency = latency
        self.min_speech_s = min_speech_ms / 1000
        self.on_ignored = on_ignored or (lambda text, reason: None)
        self.ignored = 0
        self.utterance_log = utterance_log  # optional diagnostics (metrics/utterance_log.py)
        self.turn_detector = turn_detector  # Smart Turn (voice/turn_detector.py) or None
        self.max_wait = max_wait_ms / 1000  # cap when Smart Turn says "not finished"
        self.entity_wait = entity_wait_ms / 1000  # entity mode: silence needed to end the turn
        self.entity_max = entity_max_ms / 1000  # entity mode, pause right after a digit group
        self.entity_context = ""  # Nexa's last answer (did it ask for a number / email / ...?)
        self.listening = threading.Event()
        self.listening.set()
        self.muted = False  # user pressed "mute": audio is ignored, nothing is heard
        self._stop = threading.Event()
        self._reset = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        drain = getattr(self.source, "drain", None)
        if drain:  # audio from before we started listening is stale (and has old timestamps)
            drain()
        self._thread = threading.Thread(target=self._run, name="audio-frontend", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def pause_listening(self) -> None:
        self.listening.clear()

    def reset_audio(self) -> None:
        """The mic changed (hot-plug): drop any half-heard utterance, keep the listening state."""
        self._reset.set()

    def resume_listening(self) -> None:
        """Listen again from now on; anything heard while paused (the agent's voice) is dropped."""
        self._reset.set()
        self.listening.set()

    def _save_utterance(self, pending: _Pending, reason: str | None) -> None:
        log = self.utterance_log
        if log is not None and log.enabled:
            try:
                log.save(self.stt.audio(), pending.text, speech_s=round(pending.speech_s, 2),
                         ignored=reason or "", mode=self.stt.last_final.get("mode", ""))
            except OSError:
                pass  # diagnostics must never break listening

    def _wait_for(self, pending: _Pending) -> float:
        """Silence needed before this turn commits. Entity mode overrides Smart Turn."""
        entity = pending.entity
        if entity.kind:
            if entity.complete:
                return self.join_window
            return self.entity_max if entity.trailing else self.entity_wait
        return self.max_wait if pending.complete is False else self.join_window

    def _mark(self, event: str, at: float | None = None, **extra) -> None:
        if self.latency:
            self.latency.mark(event, at=at, **extra)

    def _run(self) -> None:
        pre_roll: deque[np.ndarray] = deque(maxlen=self.pre_roll_blocks)
        gap: list[np.ndarray] = []
        pending: _Pending | None = None
        # Positions are counted in the VAD's own coordinates (samples it has processed since its
        # last reset), because VAD events report positions that way. Blocks skipped while the
        # agent speaks are not counted, and the counter restarts with the VAD.
        vad_samples = origin = 0
        shown = ""
        speech_s = 0.0  # detected speech in this turn, summed over its pauses
        segment_start = 0.0
        while not self._stop.is_set():
            try:
                arrived, block = self.source.read(timeout=0.1)
            except queue.Empty:
                arrived, block = time.perf_counter(), None
            if self._reset.is_set():  # (re)start listening with a clean state
                self._reset.clear()
                if pending and pending.speculated:
                    self.emit(TurnReopen(time.perf_counter()))  # drop the speculative answer
                self.vad.reset()
                vad_samples = origin = 0
                self.stt.cancel()
                pre_roll.clear()
                gap, pending, shown = [], None, ""
                speech_s = 0.0
            if self.muted and block is not None:  # drop audio, forget any half-heard turn
                if self.stt.active or pending:
                    if pending and pending.speculated:
                        self.emit(TurnReopen(time.perf_counter()))
                    self.stt.cancel()
                    gap, pending, shown, speech_s = [], None, "", 0.0
                    self.vad.reset()
                    vad_samples = origin = 0
                continue
            if not self.listening.is_set() or block is None:
                if block is not None:
                    pre_roll.append(block)
                continue

            vad_samples += len(block)
            events = self.vad.process(block)
            if self.stt.active:
                self.stt.feed(block)
            elif pending:
                gap.append(block)
            else:
                pre_roll.append(block)

            for event in events:
                happened = arrived - (vad_samples - event.sample) / SAMPLE_RATE
                if event.kind == "speech_start":
                    segment_start = happened
                    if pending:  # a pause inside the join window: the same turn goes on
                        self.stt.resume(np.concatenate(gap) if gap else None)
                        pending, gap = None, []
                        self._mark("turn_reopen", at=happened)
                        self.emit(TurnReopen(happened))
                        continue
                    pre = np.concatenate(pre_roll) if pre_roll else None
                    origin = vad_samples - (len(pre) if pre is not None else 0)
                    self.stt.start(pre)
                    pre_roll.clear()
                    shown = ""
                    speech_s = 0.0
                    if self.latency:
                        self.latency.next_turn()
                    self._mark("speech_start", at=happened)
                    self.emit(SpeechStart(happened))
                elif event.kind == "speech_end" and self.stt.active:
                    text = self.stt.finish(speech_end_sample=event.sample - origin)
                    ready = time.perf_counter()
                    info = self.stt.last_final
                    speech_s += max(0.0, happened - segment_start)
                    pending = _Pending(text, happened, ready, speech_s)
                    self._mark("speech_end", at=happened)
                    self._mark("stt_final", at=ready, mode=info.get("mode"))
                    self.emit(SpeechEnd(happened))
                    self.emit(FinalText(text, ready, info.get("ms", 0.0), info.get("mode", "")))
                    speculate = ignore_reason(text, speech_s, self.min_speech_s) is None
                    probability, why = None, ""
                    if speculate:
                        smart = None
                        if self.turn_detector is not None:
                            try:
                                smart = self.turn_detector.is_complete(self.stt.audio())
                                probability = smart[1]
                            except Exception as error:  # noqa: BLE001 - never let it stop listening
                                self.turn_detector = None  # fall back to the silence-only rule
                                self.on_ignored("", f"Smart Turn failed ({error}); using the silence rule")
                        pending.complete, why = turn_complete(text, smart, end_logprob=info.get("end_logprob"))
                        pending.entity = analyse_entity(text, self.entity_context)
                        if pending.entity.kind:
                            why = f"entity mode ({pending.entity.kind}" + (
                                ", looks complete)" if pending.entity.complete else
                                ", after a group)" if pending.entity.trailing else ")")
                    pending.why = why
                    pending.speculated = speculate
                    self._mark("turn_soft_end", complete=pending.complete, why=why,
                               probability=None if probability is None else round(probability, 3))
                    self.emit(SoftEnd(text, happened, ready, speculate, pending.complete, probability))

            if self.stt.active and self.stt.partial_text != shown:
                shown = self.stt.partial_text
                self.emit(PartialText(shown))

            wait = self._wait_for(pending) if pending else self.join_window
            if pending and arrived - pending.speech_end >= wait:
                reason = ignore_reason(pending.text, pending.speech_s, self.min_speech_s)
                self._save_utterance(pending, reason)
                if reason:  # noise / a filler sound: don't answer, keep listening
                    self.ignored += 1
                    self.on_ignored(pending.text, reason)
                    self.stt.cancel()
                    pending, gap, speech_s = None, [], 0.0
                    continue
                now = time.perf_counter()
                self.listening.clear()  # the orchestrator resumes listening after the answer
                self._mark("turn_commit", at=now, why=pending.why)
                self.emit(TurnCommit(pending.text, pending.speech_end, pending.final_ready, now,
                                     reason=pending.why))
                pending, gap = None, []


# ---------------------------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------------------------

@dataclass
class TurnStats:
    user_text: str
    answer: str = ""
    speech_end: float = 0.0
    final_ready: float = 0.0
    commit: float = 0.0
    events: dict[str, float] = field(default_factory=dict)
    error: str = ""
    interrupted: bool = False
    speculative: bool = False  # the answer was prepared before the turn was committed
    commit_reason: str = ""  # why the turn ended when it did
    slow_cause: str = ""  # why the LLM's first token was slow (if it was)
    prompt_tokens: int = 0  # Ollama prompt_eval_count (whole prompt)
    prompt_cached: int = 0  # ... of which came from the prompt cache
    spoken_s: float = 0.0  # seconds of speech that reached the sound card
    speaker: str = ""  # which speaker it went to

    def ms(self, start: str, end: str) -> float | None:
        points = {"speech_end": self.speech_end, "stt_final": self.final_ready,
                  "turn_commit": self.commit, **self.events}
        if start in points and end in points and points[start] and points[end]:
            return (points[end] - points[start]) * 1000
        return None


class ConsoleUI:
    """What the user sees in the terminal. Replace with another object for tests/servers."""

    def state(self, name: str) -> None:
        if name == "listening":
            print("\n[listening]", flush=True)
        elif name == "speaking":
            print("[speaking - not listening until the answer ends]", flush=True)

    def user_partial(self, text: str) -> None:
        print(f"\r  You: {text} ...", end="", flush=True)

    def user_final(self, text: str) -> None:
        print(f"\r  You: {text}      ", flush=True)

    def agent_start(self) -> None:
        print("Agent: ", end="", flush=True)

    def agent_delta(self, text: str) -> None:
        print(text, end="", flush=True)

    def turn_done(self, stats: TurnStats) -> None:
        print()
        parts = [("heard after", "speech_end", "playback_start"), ("STT", "speech_end", "stt_final"),
                 ("join wait", "stt_final", "turn_commit"), ("LLM 1st token", "turn_commit", "llm_first_token"),
                 ("1st audio", "llm_first_token", "tts_first_audio")]
        shown = [f"{label} {value:.0f} ms" for label, a, b in parts if (value := stats.ms(a, b)) is not None]
        if shown:
            print("   [" + " | ".join(shown) + "]", flush=True)
        if stats.error:
            print(f"   [error: {stats.error}]", flush=True)
        print(f"   [spoke {stats.spoken_s:.1f} s on {stats.speaker or 'no speaker'}]", flush=True)


@dataclass
class _Answer:
    """One answer being prepared (speculatively) or given."""

    text: str
    speech_end: float
    final_ready: float
    gate: AudioGate
    speculative: bool
    started: float
    future: object = None
    stream: object = None
    commit: TurnCommit | None = None


class Orchestrator:
    def __init__(self, frontend: AudioFrontEnd, llm, builder: PromptBuilder, memory: Memory,
                 tts, player, latency: LatencyLog | None = None, warmer=None, sink=None,
                 ui: ConsoleUI | None = None, chunker_factory: Callable[[], ClauseChunker] = ClauseChunker,
                 on_state: Callable[[str], None] | None = None, speculate: bool = True,
                 slow_token_ms: float = 200) -> None:
        self.frontend = frontend
        self.llm = llm
        self.builder = builder
        self.memory = memory
        self.tts = tts
        self.player = player
        self.latency = latency
        self.warmer = warmer
        self.ui = ui or ConsoleUI()
        self.chunker_factory = chunker_factory
        self.on_state = on_state or (lambda name: None)
        self.speculate = speculate
        self.slow_token_ms = slow_token_ms
        self.state = "listening"
        self.turns: list[TurnStats] = []
        self.slow_tokens: list[dict] = []  # every LLM first token > slow_token_ms, with its cause
        self.spec_started = 0
        self.spec_cancelled = 0
        self._events: dict[str, float] = {}
        self._stop = asyncio.Event()
        self._stream = None  # the LLM stream of the answer being given (for interrupt)
        self._interrupted = False
        self._answer: _Answer | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="respond")
        self._out = sink or player  # where released audio goes
        self._switch = GateSwitch()
        self.player.on_event = self._record
        self.worker = TTSWorker(tts, self._switch, on_event=self._record)

    # -- events from the player / TTS worker (their own threads) ---------------------------------
    def _record(self, name: str, at: float) -> None:
        if name not in self._events:
            self._events[name] = at
            if self.latency and name in ("tts_first_audio", "playback_start"):
                self.latency.mark(name, at=at)

    def _mark(self, name: str, at: float | None = None, **extra) -> None:
        if self.latency:
            self.latency.mark(name, at=at, **extra)

    def _set_state(self, name: str) -> None:
        self.state = name
        self.ui.state(name)
        self.on_state(name)

    # -- main loop -----------------------------------------------------------------------------
    async def run(self, max_turns: int | None = None) -> list[TurnStats]:
        loop = asyncio.get_running_loop()
        inbox: asyncio.Queue = asyncio.Queue()
        self.frontend.emit = lambda event: loop.call_soon_threadsafe(inbox.put_nowait, event)
        self.frontend.start()
        self._set_state("listening")
        try:
            while not self._stop.is_set():
                try:
                    event = await asyncio.wait_for(inbox.get(), timeout=0.2)
                except asyncio.TimeoutError:
                    continue
                if isinstance(event, (SpeechStart, SpeechEnd)):
                    # Wake the GPU while the user is still talking. Without speculation it is kicked
                    # again at speech end (the LLM request comes ~0.5 s later). With speculation
                    # the LLM starts right at the soft end and keeps the GPU busy itself, and a
                    # nudge there only competes with the LLM and Kokoro (measured: TTS first
                    # audio 247 -> 505 ms).
                    if self.warmer and (isinstance(event, SpeechStart) or not self.speculate):
                        self.warmer.kick()
                elif isinstance(event, PartialText):
                    self.ui.user_partial(event.text)
                    # Keep the GPU warm during long sentences: measured, one kick at speech start
                    # cools down within ~2.5 s (prompt eval ~175 ms instead of ~20 ms).
                    if self.warmer and time.perf_counter() - self.warmer._last > 1.5:
                        self.warmer.kick()
                elif isinstance(event, SoftEnd):
                    await self._cancel_answer()
                    if self.speculate and event.speculate and event.text.strip():
                        self._start_answer(event.text, event.speech_end, event.final_ready, speculative=True)
                elif isinstance(event, TurnReopen):
                    await self._cancel_answer()
                elif isinstance(event, TurnCommit):
                    if not event.text.strip():  # noise, a cough: nothing to answer
                        await self._cancel_answer()
                        self.frontend.resume_listening()
                        continue
                    self.ui.user_final(event.text)
                    self._set_state("thinking")
                    answer = self._answer
                    if answer is None or answer.text != event.text:
                        await self._cancel_answer()
                        answer = self._start_answer(event.text, event.speech_end, event.final_ready,
                                                    speculative=False)
                    answer.commit = event
                    answer.gate.release()  # held audio plays now; later audio goes straight through
                    stats = await asyncio.wrap_future(answer.future)
                    self._answer = None
                    if stats is not None:
                        self.turns.append(stats)
                        self.ui.turn_done(stats)
                    self.frontend.resume_listening()
                    self._set_state("listening")
                    if max_turns and len(self.turns) >= max_turns:
                        break
        finally:
            await self._cancel_answer()
            self.frontend.stop()
        return self.turns

    def _start_answer(self, text: str, speech_end: float, final_ready: float, speculative: bool) -> _Answer:
        gate = AudioGate(self._out)
        answer = _Answer(text, speech_end, final_ready, gate, speculative, time.perf_counter())
        self._answer = answer
        if speculative:
            self.spec_started += 1
            self._mark("speculative_start", at=answer.started)
        answer.future = self._executor.submit(self._answer_turn, answer)
        return answer

    async def _cancel_answer(self) -> None:
        """Drop the speculative answer: cancel the LLM stream and TTS, discard held audio."""
        answer, self._answer = self._answer, None
        if answer is None or answer.gate.released:
            return
        answer.gate.discard()
        if answer.stream is not None:
            answer.stream.cancel()
        self.worker.cancel()
        self.spec_cancelled += 1
        self._mark("llm_cancel")
        await asyncio.wrap_future(answer.future)

    def stop(self) -> None:
        self._stop.set()
        answer = self._answer
        if answer is not None:
            answer.gate.discard()
        self.llm.cancel()
        self.worker.cancel()
        self.player.stop()

    def interrupt(self) -> None:
        """Stop the current answer now (the "Stop" button). Safe from any thread."""
        if self.state not in ("thinking", "speaking"):
            return
        self._interrupted = True
        stream = self._stream
        if stream is not None:
            stream.cancel()
        self.worker.cancel()
        self.player.stop()

    def new_conversation(self) -> None:
        """Forget the conversation so far (the "New chat" button)."""
        self.memory.clear()

    def set_muted(self, muted: bool) -> None:
        self.frontend.muted = muted

    def close(self) -> None:
        self.stop()
        self.worker.close()
        self._executor.shutdown(wait=False)

    # -- one answer (executor thread) --------------------------------------------------------------
    def _respond(self, commit: TurnCommit) -> TurnStats:
        """Answer a committed turn directly (no speculation). Used by tests and simple callers."""
        answer = _Answer(commit.text, commit.speech_end, commit.final_ready, AudioGate(self._out),
                         False, time.perf_counter(), commit=commit)
        answer.gate.release()
        return self._answer_turn(answer)

    def _answer_turn(self, answer: _Answer) -> TurnStats | None:
        """Generate and speak `answer`. Audio stays in its gate until commit; returns None if it
        was discarded (the user continued) before commit."""
        self._events = {}
        gate = answer.gate
        messages = self.builder.build(self.memory, answer.text)
        self.worker.new_turn()
        self._switch.gate = gate
        self.player.reset_counter()
        self.player.begin_utterance()
        chunker = self.chunker_factory()
        text: list[str] = []
        shown: list[str] = []  # UI text held back until commit
        ui_live = False
        speaking = False
        requested = time.perf_counter()
        context = self._request_context()
        self._mark("llm_request", at=requested, speculative=answer.speculative)
        stream = self.llm.stream(messages)
        answer.stream = stream
        self._stream, self._interrupted = stream, False
        error = ""
        first_token = None

        def show(piece: str | None = None) -> None:
            nonlocal ui_live, speaking
            if not gate.released:
                if piece:
                    shown.append(piece)
                return
            if not ui_live:
                ui_live = True
                self.ui.agent_start()
                for held in shown:
                    self.ui.agent_delta(held)
            if piece:
                self.ui.agent_delta(piece)
            if text and not speaking:
                speaking = True
                self._set_state("speaking")

        try:
            for delta in stream:
                if gate.discarded:
                    break
                if delta.content:
                    if first_token is None:
                        first_token = time.perf_counter()
                        self._events["llm_first_token"] = first_token
                        self._mark("llm_first_token", at=first_token, speculative=answer.speculative)
                    text.append(delta.content)
                    show(delta.content)
                    if self._interrupted:
                        break
                    for clause in chunker.feed(delta.content):
                        self.worker.submit(clause)
            if not (self._interrupted or gate.discarded):
                for clause in chunker.flush():
                    self.worker.submit(clause)
            self._events["llm_done"] = time.perf_counter()
            self._mark("llm_done", at=self._events["llm_done"])
            if not gate.discarded:
                self.builder.calibrate(messages, stream.stats)
        except LLMError as error_:
            error = str(error_)
        slow_cause = ""
        if first_token is not None and (first_token - requested) * 1000 > self.slow_token_ms:
            slow_cause = "; ".join(self._explain_slow_token(requested, first_token, stream, context)["causes"])
        self.worker.wait_idle(60)
        if not gate.decided.wait(30):  # no commit / reopen came: never keep a held answer
            gate.discard()
        if gate.discarded:
            self._stream = None
            return None
        show()  # the answer was committed: show held text now
        self.player.wait_until_done()
        self.player.end_utterance()
        self._stream = None
        commit = answer.commit
        stats = TurnStats(answer.text, speech_end=answer.speech_end, final_ready=answer.final_ready,
                          commit=commit.at if commit else time.perf_counter())
        stats.error = error
        stats.interrupted = self._interrupted
        stats.answer = "".join(text).strip()
        stats.events = dict(self._events)
        stats.events["llm_request"] = requested
        stats.speculative = answer.speculative
        stats.commit_reason = commit.reason if commit else ""
        stats.slow_cause = slow_cause
        stats.prompt_tokens = (stream.stats or {}).get("prompt_eval_count", 0)
        stats.prompt_cached = (stream.stats or {}).get("prompt_eval_cached_count", 0)
        stats.spoken_s = self.player.played_samples / getattr(self.player, "sample_rate", 24_000)
        device = getattr(self.player, "device", None)
        if device is not None and getattr(self.player, "is_open", True):
            stats.speaker = device.label
        heard = self.worker.heard_text(self.player.played_samples) or stats.answer
        if hasattr(self.frontend, "entity_context"):
            self.frontend.entity_context = heard  # did Nexa just ask for a number / email / ...?
        self.memory.add_user(answer.text)
        if heard:
            self.memory.add_assistant(heard)
        return stats

    # -- p95 watch: why was the first token slow? -----------------------------------------------------
    def _request_context(self) -> dict:
        warmer = self.warmer
        active = getattr(self.llm, "_active", None)
        return {
            "since_nudge_s": (time.perf_counter() - warmer._last) if warmer and warmer._last else None,
            "nudge_running": bool(warmer and warmer._busy.locked()),
            "tts_busy": not self.worker._idle.is_set(),
            "open_requests": len(active) if active is not None else 0,
        }

    def _explain_slow_token(self, requested: float, first_token: float, stream, context: dict) -> dict:
        stats = getattr(stream, "stats", {}) or {}
        causes = []
        load_ms = stats.get("load_duration", 0) / 1e6
        prompt_ms = stats.get("prompt_eval_duration", 0) / 1e6
        if load_ms > 50:
            causes.append(f"model load {load_ms:.0f} ms")
        new_tokens = stats.get("prompt_eval_count", 0) - stats.get("prompt_eval_cached_count", 0)
        if new_tokens > 100:
            causes.append(f"prompt cache miss ({new_tokens} new of {stats.get('prompt_eval_count', 0)} tokens, "
                          f"{prompt_ms:.0f} ms)")
        if getattr(stream, "retries", 0):
            causes.append("stuck request retried")
        if context["open_requests"] > 0:
            causes.append(f"Ollama queue ({context['open_requests']} request(s) still open)")
        if context["tts_busy"] or context["nudge_running"]:
            causes.append("GPU contention (" + ("TTS" if context["tts_busy"] else "GPU nudge") + " running)")
        if context["since_nudge_s"] is not None and context["since_nudge_s"] > 2.5:
            causes.append(f"cold GPU (last nudge {context['since_nudge_s']:.1f} s before)")
        if not causes:
            causes.append(f"unknown (prompt eval {prompt_ms:.0f} ms)")
        record = {"ttft_ms": round((first_token - requested) * 1000), "causes": causes}
        self.slow_tokens.append(record)
        self._mark("llm_slow", at=first_token, **record)
        return record
