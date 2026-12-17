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
- Barge-in (plan 1b step 4, `bargein=True`, needs echo cancellation in the audio source): the mic
  stays live while Nexa thinks and speaks. Speech pauses the speaker at once; speech longer than
  `backchannel_max` (or a short real word) interrupts: LLM + TTS are cancelled and memory keeps
  only what was heard. A backchannel ("yeah"), a cough or a click resumes the answer where it
  paused. If nothing was heard yet, the new words continue the last turn ("Run all the unit" +
  "tests"). Without barge-in the mic is not listened to while the agent thinks and speaks.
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
from pipeline.bargein import BargeInStats, classify, echo_similarity, is_backchannel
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
from pipeline.vocabulary import spelled_words
from voice.stt import join_words


def unsure_words(words: list, rule: tuple[float, int, float] | None) -> tuple[str, ...]:
    """Plan A5: the words below the log-probability limit, if there are enough of them (count
    and share of the turn, from settings), else ()."""
    if not rule or not words:
        return ()
    limit, min_words, min_share = rule
    unsure = tuple(w for w, low in words if low < limit)
    if len(unsure) >= min_words and len(unsure) / len(words) >= min_share:
        return unsure
    return ()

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
    words: list = field(default_factory=list)  # (word, log-probability) of the final transcript
    unsure: tuple[str, ...] = ()
    voice: object = None  # Voice ID verdict (voice.speaker_id.VoiceCheck) or None
    short_yours: bool = False  # under min_speech_s, but Voice ID says it's you ("Hello?"): answer it


class AudioFrontEnd:
    """Mic blocks in, turn events out. Runs in its own thread."""

    def __init__(self, source: AudioSource, vad, stt, emit: Callable[[object], None] | None = None,
                 pre_roll_ms: int = 500, join_window_ms: int = 700, latency: LatencyLog | None = None,
                 min_speech_ms: int = 350, on_ignored: Callable[[str, str], None] | None = None,
                 utterance_log=None, turn_detector=None, max_wait_ms: int = 1600,
                 entity_wait_ms: int = 1200, entity_max_ms: int = 1800, bargein: bool = False,
                 vocabulary=None, unsure_rule: tuple[float, int, float] | None = None, listen_log=None,
                 voice_id=None):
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
        self.bargein = bargein  # keep listening while the agent answers (needs echo cancellation)
        self.vocabulary = vocabulary  # pipeline.vocabulary.Vocabulary or None
        self.unsure_rule = unsure_rule  # (word log-probability, min words, min share) for A5, or None
        self.listen_log = listen_log  # listen test: every committed turn saved (audio + text)
        self.voice_id = voice_id  # voice.speaker_id.VoiceID: ignore other people's speech, or None
        self.voice_id_paused = False  # while enrolling: everyone passes
        self.split_threshold = 0.42  # a 1 s window this close to your voice is you (voice_turn)
        self.split_min_mine_s = 1.0  # with another voice in the turn, this much of yours to answer
        # A real word shorter than min_speech_s ("Hello?", "Hey.") is answered when Voice ID is
        # sure it's you (live 2026-12-17: your short words 0.49-0.52, a friend's 0.28-0.37).
        # Without a profile the old rule stays: too short = noise. Barge-in already stops Nexa
        # for a short real word, so dropping it here left Nexa silent ("why you are ignoring").
        self.short_word_min_s = 0.15
        # Your voice for this long but no English words (Urdu, Punjabi: the recogniser is
        # English-only and returns nothing): say `not_english_reply` instead of staying silent,
        # at most once per `not_english_every_s`. "" = off.
        self.not_english_reply = ""
        self.not_english_min_s = 1.5
        self.not_english_every_s = 30.0
        self._not_english_at = -1e9
        self.short_word_threshold = 0.45
        self.audio_tap: Callable[[np.ndarray, str], None] | None = None  # (speech audio, text) per turn
        self.speech_end_sample = 0  # where the last speech ended inside the utterance audio
        # While the agent answers, the VAD opens a segment faster (1 window instead of 2, and
        # threshold 0.4 between Nexa's words: ~35 ms sooner, measured 2026-10-03), so the speaker
        # pauses sooner. While Nexa's voice reaching the mic is loud the threshold stays 0.5:
        # at 0.4 a leaked "Okay" of its own paused it once in 340 s (bench, laptop speakers).
        self.agent_active = False
        self._fast_vad = False
        self._vad_normal = (getattr(vad, "threshold", 0.5), getattr(vad, "start_windows", 2))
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

    def drop_turn(self) -> None:
        """Forget the utterance in progress (a backchannel or a cough during the answer)."""
        self._reset.set()

    def _save_utterance(self, pending: _Pending, reason: str | None) -> None:
        log = self.utterance_log
        if log is not None and log.enabled:
            try:
                log.save(self.stt.audio(), pending.text, speech_s=round(pending.speech_s, 2),
                         ignored=reason or "", mode=self.stt.last_final.get("mode", ""),
                         voice=None if pending.voice is None else pending.voice.score)
            except OSError:
                pass  # diagnostics must never break listening

    def voice_check(self, audio: np.ndarray | None = None):
        """Voice ID verdict for `audio` (default: the utterance so far), or None (off / not
        enrolled / paused). Never raises: a failing check lets the turn through."""
        voice_id = self.voice_id
        if voice_id is None or self.voice_id_paused or not voice_id.enrolled:
            return None
        try:
            if audio is None:
                audio = self.stt.audio() if self.stt.active else None
            return voice_id.check(audio) if audio is not None and len(audio) else None
        except Exception:  # noqa: BLE001 - Voice ID must never stop Nexa from listening
            return None

    def _yours_without_words(self, now: float) -> bool:
        """The turn had no words, but at least `not_english_min_s` of it was your voice (and the
        English-only notice is on and not said in the last `not_english_every_s`). Live
        2026-12-17 14:56-14:59: you spoke Urdu, Voice ID 0.54-0.64, Parakeet v2 and v3 both
        returned nothing; Nexa stayed silent and looked stuck."""
        if not self.not_english_reply or now - self._not_english_at < self.not_english_every_s:
            return False
        voice_id = self.voice_id
        if voice_id is None or self.voice_id_paused or not voice_id.enrolled:
            return False
        try:
            audio = self.stt.audio()[: max(0, int(self.speech_end_sample))]
            whole = voice_id.check(audio) if len(audio) else None
            if whole is None or not whole.ok:
                return False
            split = voice_id.split(audio, threshold=self.split_threshold)
            mine = split.mine if split is not None else whole.seconds
            if mine < self.not_english_min_s:
                return False
        except Exception:  # noqa: BLE001 - Voice ID must never stop Nexa from listening
            return False
        self._not_english_at = now
        return True

    def _short_word(self, text: str, speech_s: float) -> bool:
        """Too short for the noise rule, but a real word long enough to check whose voice it is."""
        return (speech_s >= self.short_word_min_s
                and ignore_reason(text, self.min_speech_s, self.min_speech_s) is None)

    def _short_voice(self, audio: np.ndarray):
        """Voice ID for a short word, with the stricter short-word bar. None: no profile/off."""
        check = self.voice_check(audio)
        if check is None:
            return None
        from voice.speaker_id import VoiceCheck

        bar = max(check.threshold, self.short_word_threshold)
        return VoiceCheck(check.score, check.score >= bar, check.seconds, bar)

    def voice_turn(self, audio: np.ndarray, text: str):
        """Voice ID for a finished turn, window by window: (verdict, split, your words).

        Turns are judged by who spoke when (VoiceID.split), not by one score for the whole
        turn: a friend talking before, after or between your words used to pull a mixed turn
        either way (answered with their words in it, or your question dropped). Now:
        - only your voice -> answered as heard; only someone else -> ignored;
        - both -> their part is silenced and the turn transcribed again: your words only.
        Short turns (< 1 s) keep the single whole-turn check. Never raises."""
        voice_id = self.voice_id
        if voice_id is None or self.voice_id_paused or not voice_id.enrolled or audio is None or not len(audio):
            return None, None, None
        try:
            whole = voice_id.check(audio)
            split = voice_id.split(audio, threshold=self.split_threshold)
            if split is None:  # too short for windows
                return whole, None, None
            from voice.speaker_id import VoiceCheck

            mine_enough = split.mine >= self.split_min_mine_s or (split.mine > 0 and split.other == 0)
            verdict = VoiceCheck(whole.score, mine_enough, whole.seconds, whole.threshold)
            if not mine_enough or not split.mixed:
                return verdict, split, None
            mine_text = self.stt.final_engine.transcribe(split.keep).strip()
            if not mine_text:  # nothing left to read: keep the turn if it was mostly you
                return VoiceCheck(whole.score, split.mine >= split.other, whole.seconds, whole.threshold), split, None
            return verdict, split, mine_text
        except Exception:  # noqa: BLE001 - Voice ID must never stop Nexa from listening
            return None, None, None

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
            fast = self.bargein and self.agent_active
            if hasattr(self.vad, "start_windows") and (fast or self._fast_vad):
                self._fast_vad = fast
                canceller = getattr(self.source, "canceller", None)
                loud = canceller is not None and canceller.echo_loud
                threshold, windows = ((0.5 if loud else 0.4), 1) if fast else self._vad_normal
                self.vad.threshold, self.vad.start_windows = threshold, windows
                self.vad.neg_threshold = max(threshold - 0.15, 0.01)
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
                    if pending and pending.voice is not None and not pending.voice.ok:
                        # Someone else spoke, then speech again within the join window: a new
                        # turn, not the same one. Joined, your question right after a friend's
                        # words was one mixed turn that came out with no words (live 14:56:23,
                        # 14:56:37, 14:56:52: you 0.2 s after them, no reply).
                        reason = ignore_reason(pending.text, pending.speech_s, self.min_speech_s) \
                            or pending.voice.describe()
                        self._save_utterance(pending, reason)
                        self.ignored += 1
                        self.on_ignored(pending.text, reason)
                        self.stt.cancel()
                        pre_roll.extend(gap[-self.pre_roll_blocks:])
                        pending, gap, speech_s = None, [], 0.0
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
                    self.speech_end_sample = event.sample - origin  # in this utterance's audio
                    text = self.stt.finish(speech_end_sample=self.speech_end_sample)
                    ready = time.perf_counter()
                    info = self.stt.last_final
                    speech_s += max(0.0, happened - segment_start)
                    words = info.get("words") or []
                    if self.vocabulary is not None and words:
                        words = self.vocabulary.correct(words)
                        text = join_words([w for w, _ in words])
                    pending = _Pending(text, happened, ready, speech_s, words=words,
                                       unsure=unsure_words(words, self.unsure_rule))
                    speculate = ignore_reason(text, speech_s, self.min_speech_s) is None
                    split = None
                    if not speculate and self._short_word(text, speech_s):
                        pending.voice = self._short_voice(self.stt.audio()[: max(0, self.speech_end_sample)])
                        pending.short_yours = speculate = pending.voice is not None and pending.voice.ok
                    elif speculate:  # someone else talking? (~40-200 ms, inside the join wait)
                        pending.voice, split, mine_text = self.voice_turn(
                            self.stt.audio()[: max(0, self.speech_end_sample)], text)
                        if mine_text is not None and mine_text != text:  # another voice was cut out
                            text = mine_text
                            pending = _Pending(text, happened, ready, speech_s, voice=pending.voice)
                            self.stt.partial_text = text
                        speculate = (pending.voice is None or pending.voice.ok) and \
                            ignore_reason(text, speech_s, self.min_speech_s) is None
                    self._mark("speech_end", at=happened)
                    self._mark("stt_final", at=ready, mode=info.get("mode"))
                    self.emit(SpeechEnd(happened))
                    self.emit(FinalText(text, ready, info.get("ms", 0.0), info.get("mode", ""), pending.voice))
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
                               probability=None if probability is None else round(probability, 3),
                               **({"voice": pending.voice.score, "voice_ok": pending.voice.ok}
                                  if pending.voice is not None else {}),
                               **({"voice_mine_s": split.mine, "voice_other_s": split.other}
                                  if split is not None else {}))
                    self.emit(SoftEnd(text, happened, ready, speculate, pending.complete, probability,
                                      unsure=pending.unsure))

            if self.stt.active and self.stt.partial_text != shown:
                shown = self.stt.partial_text
                self.emit(PartialText(shown))

            wait = self._wait_for(pending) if pending else self.join_window
            if pending and arrived - pending.speech_end >= wait:
                reason = ignore_reason(pending.text, pending.speech_s, self.min_speech_s)
                reply = ""
                if reason == "no words recognised" and self._yours_without_words(arrived):
                    reason, reply = None, self.not_english_reply
                if reason is not None and pending.short_yours and \
                        ignore_reason(pending.text, self.min_speech_s, self.min_speech_s) is None:
                    reason = None  # a short word, and Voice ID says it's you
                if reason is None and pending.voice is not None and not pending.voice.ok:
                    reason = pending.voice.describe()  # someone else: don't answer, keep listening
                self._save_utterance(pending, reason or ("not English: told you" if reply else None))
                if reason:  # noise / a filler sound: don't answer, keep listening
                    self.ignored += 1
                    self.on_ignored(pending.text, reason)
                    self.stt.cancel()
                    pending, gap, speech_s = None, [], 0.0
                    continue
                now = time.perf_counter()
                if not self.bargein:
                    self.listening.clear()  # the orchestrator resumes listening after the answer
                self._mark("turn_commit", at=now, why=pending.why)
                if self.vocabulary is not None and pending.entity.kind == "spelling":
                    for name in spelled_words(pending.text):  # a name you spelled: remember it
                        self.vocabulary.add_told(name)
                if self.listen_log is not None and self.listen_log.enabled:
                    self.listen_log.save(self.stt.audio(), pending.text, words=pending.words,
                                         unsure=list(pending.unsure), why=pending.why,
                                         speech_end_sample=int(self.speech_end_sample),
                                         voice=None if pending.voice is None else pending.voice.score)
                tap = None if reply else self.audio_tap
                if tap is not None:  # Voice ID enrolment collects your sentences
                    try:
                        tap(self.stt.audio()[: max(0, int(self.speech_end_sample))], pending.text)
                    except Exception:  # noqa: BLE001, S110 - never stop listening for a listener
                        pass
                self.emit(TurnCommit(pending.text, pending.speech_end, pending.final_ready, now,
                                     reason=pending.why, unsure=pending.unsure, reply=reply))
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
            print("[speaking]", flush=True)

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
    unsure: tuple[str, ...] = ()
    prompt_text: str = ""  # what the model gets (text + unsure-word note); memory keeps `text`
    fixed: str = ""  # say exactly this, without the model (TurnCommit.reply)
    carry: bool = False  # interrupted before anything was heard: the next turn continues this one


class _FixedReply:
    """An LLM stream that only says `text` (a notice such as "I only understand English")."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.stats: dict = {}

    def __iter__(self):
        from agent.llm import Delta

        yield Delta(content=self.text, done=True)

    def cancel(self) -> None:
        pass


@dataclass(frozen=True)
class _AnswerDone:
    answer: _Answer


class Orchestrator:
    def __init__(self, frontend: AudioFrontEnd, llm, builder: PromptBuilder, memory: Memory,
                 tts, player, latency: LatencyLog | None = None, warmer=None, sink=None,
                 ui: ConsoleUI | None = None, chunker_factory: Callable[[], ClauseChunker] = ClauseChunker,
                 on_state: Callable[[str], None] | None = None, speculate: bool = True,
                 slow_token_ms: float = 200, bargein: bool = False, canceller=None,
                 backchannel_max_ms: int = 500, vad_end_ms: int = 200, warmup_pause_ms: int = 300,
                 early_ms: int = 500, repeat_max_in_row: int = 1, voice_first: bool = True,
                 voice_first_ms: int = 450, voice_recheck_ms: int = 800, voice_other_max: float = 0.25) -> None:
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
        self._barged = False  # the interruption was the user talking over the answer
        self._answer: _Answer | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="respond")
        self._out = sink or player  # where released audio goes
        self._switch = GateSwitch()
        self.player.on_event = self._record
        self.worker = TTSWorker(tts, self._switch, on_event=self._record)
        # barge-in
        self.bargein = bargein
        self.canceller = canceller  # voice.aec.EchoCanceller (warm-up state) or None
        self.backchannel_max = backchannel_max_ms / 1000
        self.confirm_s = (backchannel_max_ms + vad_end_ms) / 1000  # by then a short word has ended
        self.warmup_pause_s = warmup_pause_ms / 1000
        self.early_s = early_ms / 1000
        # Voice ID first (with a voice profile): other people's speech never pauses the answer.
        # Speaker embeddings separate the user from others after ~0.4 s of speech (measured
        # 2026-12-17 on the user's recordings: you >= 0.43, others <= 0.16; ~10 ms per check),
        # so the speaker is paused only once the voice is yours ("personal VAD", cascaded).
        # Your own interruptions stop Nexa ~0.3 s later than an instant pause.
        self.voice_first = voice_first
        self.voice_first_s = voice_first_ms / 1000  # first check, this long after speech starts
        self.voice_recheck_s = voice_recheck_ms / 1000  # unsure the first time: check once more
        self.voice_other_max = voice_other_max  # below this score it is surely someone else
        self.barge_stats = BargeInStats()
        self._current: _Answer | None = None  # the committed answer being spoken
        self._barge: dict | None = None  # the barge-in in progress
        self._ignore_turn = False  # the utterance was a backchannel / cough: don't answer it
        self._carry = ""  # an interrupted turn nobody heard an answer to: the next one continues it
        self._loop = None
        self._inbox = None
        self.listen_only = False  # listen test: show what was heard, never answer
        self.repeat_max_in_row = repeat_max_in_row  # A5: unsure-word notes in a row, at most
        self._unsure_in_row = 0

    # -- events from the player / TTS worker (their own threads) ---------------------------------
    def _record(self, name: str, at: float) -> None:
        barge = self._barge
        if name == "playback_paused" and barge is not None and barge.get("paused_at") is None:
            barge["paused_at"] = at
            self.barge_stats.stop_ms.append((at - barge["start"]) * 1000)
            self._mark("bargein_stop", at=at, ms=round((at - barge["start"]) * 1000))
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
        self._inbox, self._loop = inbox, loop
        try:
            while not self._stop.is_set():
                try:
                    event = await asyncio.wait_for(inbox.get(), timeout=0.2)
                except asyncio.TimeoutError:
                    continue
                if isinstance(event, _AnswerDone):
                    if await self._settle(event.answer) and max_turns and len(self.turns) >= max_turns:
                        break
                    continue
                if self._current is not None and self.bargein:
                    await self._barge_event(event)
                if isinstance(event, SpeechStart):
                    self._ignore_turn = False  # a new utterance
                if self._ignore_turn and isinstance(event, (SoftEnd, TurnCommit)):
                    continue  # the backchannel / cough that was heard over the answer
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
                    if self._current is not None and self._interrupted:
                        await self._settle(self._current)  # interrupted: it ends within a block
                    if self._current is not None:
                        continue  # still deciding about a barge-in: no speculation over a live answer
                    if self.listen_only:
                        continue
                    if self.speculate and event.speculate and event.text.strip():
                        self._start_answer(self._merged(event.text), event.speech_end, event.final_ready,
                                           speculative=True, unsure=event.unsure)
                elif isinstance(event, TurnReopen):
                    await self._cancel_answer()
                elif isinstance(event, TurnCommit):
                    if event.reply and not event.text.strip() and self._current is None and not self.listen_only:
                        await self._cancel_answer()
                        self.ui.user_final("(not English)")
                        self._set_state("thinking")
                        answer = self._start_answer("", event.speech_end, event.final_ready,
                                                    speculative=False, fixed=event.reply)
                        answer.commit = event
                        self._answer = None
                        self._current = answer
                        self._interrupted = False
                        self.frontend.agent_active = True
                        answer.gate.release()
                        answer.future.add_done_callback(
                            lambda _f, a=answer: loop.call_soon_threadsafe(inbox.put_nowait, _AnswerDone(a)))
                        continue
                    if not event.text.strip():  # noise, a cough: nothing to answer
                        await self._cancel_answer()
                        self.frontend.resume_listening()
                        continue
                    if self.listen_only:  # listen test: show what was heard, don't answer
                        self.ui.user_final(event.text)
                        heard = getattr(self.ui, "heard", None)
                        if heard is not None:
                            heard(event.text, list(event.unsure))
                        self.frontend.resume_listening()
                        continue
                    if self._current is not None:  # the user talked over the answer: it ends now
                        self._interrupt_current("new turn")
                        if await self._settle(self._current) and max_turns and len(self.turns) >= max_turns:
                            break
                    text = self._merged(event.text)
                    self._carry = ""
                    self.ui.user_final(text)
                    self._set_state("thinking")
                    answer = self._answer
                    if answer is None or answer.text != text or answer.unsure != event.unsure:
                        await self._cancel_answer()
                        answer = self._start_answer(text, event.speech_end, event.final_ready,
                                                    speculative=False, unsure=event.unsure)
                    self._unsure_in_row = self._unsure_in_row + 1 if answer.prompt_text != answer.text else 0
                    answer.commit = event
                    self._answer = None
                    self._current = answer
                    self._interrupted = False  # (a previous interruption is settled)
                    self.frontend.agent_active = True
                    answer.gate.release()  # held audio plays now; later audio goes straight through
                    answer.future.add_done_callback(
                        lambda _f, a=answer: loop.call_soon_threadsafe(inbox.put_nowait, _AnswerDone(a)))
        finally:
            await self._cancel_answer()
            if self._current is not None:
                self._interrupt_current("stopped")
                await self._settle(self._current)
            self.frontend.stop()
        return self.turns

    def _merged(self, text: str) -> str:
        """An interrupted turn nobody heard an answer to is continued by the next words."""
        return f"{self._carry} {text}".strip() if self._carry else text

    async def _settle(self, answer: _Answer) -> bool:
        """The committed answer finished (played to the end or interrupted): book it once.
        Returns True if a turn was added."""
        if answer is not self._current:
            return False
        stats = await asyncio.wrap_future(answer.future)
        if answer is not self._current:
            return False  # booked meanwhile
        self._current = None
        self._barge = None
        self.frontend.agent_active = False
        if answer.carry:
            self._carry = answer.text
        if stats is None:
            return False
        self.turns.append(stats)
        self.ui.turn_done(stats)
        if not self.bargein:
            self.frontend.resume_listening()
        self._set_state("listening")
        return True

    # -- barge-in (asyncio thread) ----------------------------------------------------------------
    async def _barge_event(self, event) -> None:
        barge = self._barge
        if isinstance(event, SpeechStart) and barge is None:
            self._begin_barge(event.at)
        elif barge is None or barge["decided"]:
            return
        elif isinstance(event, PartialText):
            barge["partial"] = event.text
        elif isinstance(event, SpeechEnd):
            barge["ended"] = event.at
        elif isinstance(event, FinalText) and barge["ended"] is not None:
            if event.voice is not None and not event.voice.ok:  # someone else: finish the answer
                self._decide("resume", "not your voice", event.text)
                return
            speech_s = barge["ended"] - barge["start"]
            verdict, reason = classify(event.text, speech_s, self._agent_recent(),
                                       self.frontend.min_speech_s, self.backchannel_max)
            self._decide(verdict, reason, event.text)
        elif isinstance(event, TurnReopen):
            barge["ended"] = None  # the user went on speaking

    def _begin_barge(self, at: float) -> None:
        strict = self.canceller is not None and not self.canceller.warmed_up
        gated = self._voice_gated()
        barge = {"start": at, "ended": None, "partial": "", "decided": False, "paused_at": None,
                 "strict": strict, "gated": gated}
        self._barge = barge
        started = self._events.get("playback_start")
        if started is not None and at - started < self.early_s:
            self.barge_stats.early += 1
        self._mark("bargein_start", at=at, strict=strict, gated=gated)
        if not strict and not gated:
            self._pause()
        self._loop.create_task(self._barge_timer(barge))

    def _pause(self) -> None:
        self.barge_stats.pauses += 1
        if not self.player.pause():
            self.barge_stats.deferred += 1  # a protected segment plays to its end first

    def _voice_gated(self) -> bool:
        """Pause only for the enrolled user's voice (Voice ID on, a profile, not enrolling)."""
        voice_id = getattr(self.frontend, "voice_id", None)
        return (self.voice_first and voice_id is not None and bool(getattr(voice_id, "enrolled", False))
                and not getattr(self.frontend, "voice_id_paused", False)
                and callable(getattr(self.frontend, "voice_check", None)))

    async def _voice_gate(self, barge: dict) -> bool:
        """Keep talking while it's checked whose voice this is. True: yours (pause now). False:
        someone else (decided: resume), or the speech already ended (the transcript decides)."""
        loop = asyncio.get_running_loop()
        for last, after in ((False, self.voice_first_s), (True, self.voice_recheck_s)):
            await asyncio.sleep(max(0.0, barge["start"] + after - time.perf_counter()))
            if barge is not self._barge or barge["decided"] or barge["ended"] is not None:
                return False
            voice = await loop.run_in_executor(None, self.frontend.voice_check)
            if barge is not self._barge or barge["decided"]:
                return False
            if voice is None or voice.ok:  # yours (or it can't tell: behave as without Voice ID)
                self._mark("bargein_voice", ok=True, after=after, score=None if voice is None else voice.score)
                return True
            self._mark("bargein_voice", ok=False, after=after, score=voice.score)
            if last or voice.score < self.voice_other_max:
                self._decide("resume", "not your voice", barge["partial"])
                return False
        return False

    async def _barge_timer(self, barge: dict) -> None:
        if barge["gated"]:  # Nexa keeps talking until the voice is known to be yours
            if not await self._voice_gate(barge):
                return
            self._pause()
        elif barge["strict"]:  # echo canceller still converging: only pause for sustained speech
            await asyncio.sleep(self.warmup_pause_s)
            if barge is not self._barge or barge["decided"] or barge["ended"] is not None:
                return
            self._pause()
        for extra in (0.0, 0.5):  # nothing or only "okay" heard yet: give the word time to end
            await asyncio.sleep(max(0.0, barge["start"] + self.confirm_s + extra - time.perf_counter()))
            if barge is not self._barge or barge["decided"] or barge["ended"] is not None:
                return  # decided on the transcript instead
            partial = barge["partial"]
            if len(partial.split()) >= 2 and echo_similarity(partial, self._agent_recent()) >= 0.6:
                self._decide("resume", "echo", partial)
                return
            if partial.strip() and not is_backchannel(partial):
                break
        # Voice ID: only you stop the answer. Someone behind you (or Nexa's own voice leaking
        # into the mic) resumes it, so your question still gets answered.
        check = getattr(self.frontend, "voice_check", None)
        voice = await asyncio.get_running_loop().run_in_executor(None, check) if check else None
        if barge is not self._barge or barge["decided"]:
            return
        if voice is not None and not voice.ok:
            self._decide("resume", "not your voice", barge["partial"])
            return
        self._decide("interrupt", "long speech", barge["partial"])

    def _decide(self, verdict: str, reason: str, text: str) -> None:
        barge = self._barge
        if barge is None or barge["decided"]:
            return
        barge["decided"] = True
        self._mark("bargein_decision", verdict=verdict, reason=reason, text=text[:60])
        if verdict == "resume":
            self.barge_stats.resumed(reason)
            self._ignore_turn = True
            self.frontend.drop_turn()
            self.player.resume()
            self._barge = None
        else:
            self._interrupt_current(reason)

    def _interrupt_current(self, reason: str) -> None:
        """A real interruption: cancel the LLM and TTS, silence the speaker (a protected segment
        plays to its end). Memory keeps only what was heard (_answer_turn)."""
        answer = self._current
        if answer is None or answer.future.done() or self._interrupted:
            return
        self.barge_stats.interrupts += 1
        self._interrupted = True
        self._barged = True  # (the Stop button doesn't set this: nothing follows it)
        self._mark("bargein_interrupt", reason=reason)
        stream = self._stream
        if stream is not None:
            stream.cancel()
        self.worker.cancel(keep_protected=True)
        self.player.stop()
        self._set_state("listening")

    def _agent_recent(self) -> str:
        """Nexa's last ~30 heard words (to recognise its own voice in the transcript)."""
        return " ".join(self.worker.heard_text(self.player.played_samples).split()[-30:])

    def _start_answer(self, text: str, speech_end: float, final_ready: float, speculative: bool,
                      unsure: tuple[str, ...] = (), fixed: str = "") -> _Answer:
        gate = AudioGate(self._out)
        answer = _Answer(text, speech_end, final_ready, gate, speculative, time.perf_counter(), unsure=unsure,
                         fixed=fixed)
        # A5: tell the model which words were unsure (the system prompt says what to do with that)
        if unsure and self._unsure_in_row < self.repeat_max_in_row:
            answer.prompt_text = f"{text} [unsure words: {', '.join(unsure)}]"
        self._answer = answer
        self._interrupted = False  # (set here, not in the thread: an early barge-in must stick)
        self._barged = False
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
        self._interrupted = self._barged = False
        answer.gate.release()
        return self._answer_turn(answer)

    def _answer_turn(self, answer: _Answer) -> TurnStats | None:
        """Generate and speak `answer`. Audio stays in its gate until commit; returns None if it
        was discarded (the user continued) before commit."""
        self._events = {}
        gate = answer.gate
        messages = self.builder.build(self.memory, answer.prompt_text or answer.text)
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
        stream = _FixedReply(answer.fixed) if answer.fixed else self.llm.stream(messages)
        answer.stream = stream
        self._stream = stream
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
            if not gate.discarded and not answer.fixed:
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
        played = self.player.played_samples
        # Memory keeps only the clauses the user heard to the end. A cut clause is left out
        # instead of stored as a fragment: with fragments ("The internet began as...", "... —")
        # in its history the model started copying them after a few interruptions (bench,
        # 2026-10-03: 5-word answers ending in "...", "2 plus . —").
        heard = self.worker.heard_text(played, whole_clauses=self._interrupted)
        if not (heard or self._interrupted):
            heard = stats.answer  # (a fake player in tests plays nothing)
        if hasattr(self.frontend, "entity_context"):
            self.frontend.entity_context = heard  # did Nexa just ask for a number / email / ...?
        rate = getattr(self.player, "sample_rate", 24_000)
        if answer.fixed:
            return stats  # a notice, not part of the conversation: memory stays as it was
        if self._interrupted and self._barged and played < 0.3 * rate:
            answer.carry = True  # talked over before anything was heard: the next words continue it
            return stats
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
