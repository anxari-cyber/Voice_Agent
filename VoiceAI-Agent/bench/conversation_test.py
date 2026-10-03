"""Step 1.5 scripted conversation: the real pipeline, fed by recorded speech instead of a mic.

Usage: python -m bench.conversation_test [--turns 10] [--minutes 0] [--first-words 6] [--no-nudge]
                                         [--folder synthetic] [--play]

Everything is real (Silero VAD, Parakeet, Qwen3-4B via Ollama, Kokoro, the speaker) except the
microphone: a FileMic plays the recorded commands (bench/data/commands/<folder>) in real time,
waits until the agent has finished answering, then says the next one after a short pause.
The speaker runs at gain 0 unless --play.

Reports per turn and p50/p95: speech end -> first audio heard, plus STT / join wait / LLM first
token / TTS first audio, and audio underflows + gaps (the GIL check, roadmap L8).
--minutes N keeps going (cycling through the commands) for N minutes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import queue
import threading
import time
import wave
from collections import deque
from pathlib import Path

import numpy as np

from agent.llm import OllamaLLM
from agent.memory import Memory
from agent.prompt import PromptBuilder
from bench.latency_stats import compact, distribution, explain, format_distribution, is_cut_off
from config.settings import load_settings
from metrics.latency import LatencyLog
from pipeline.chunker import ClauseChunker
from pipeline.orchestrator import AudioFrontEnd, Orchestrator
from voice.gpu_warm import GpuWarmer
from voice.playback import Player
from voice.stt import streaming_from_settings
from voice.tts import kokoro_from_settings
from voice.vad import SileroVAD

BLOCK = 320  # 20 ms at 16 kHz


class FileMic:
    """Plays queued audio in real time (20 ms blocks), silence otherwise, like a real mic."""

    def __init__(self) -> None:
        self._queue: queue.Queue = queue.Queue(maxsize=500)
        self._audio = np.zeros(0, dtype=np.float32)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._queued = self._fed = 0  # samples of real audio queued / played so far
        self._marks: deque[int] = deque()  # where each command's last speech sample sits
        self.speech_ends: list[float] = []  # when each command's speech really ended (perf_counter)
        threading.Thread(target=self._run, daemon=True).start()

    def say(self, audio: np.ndarray) -> None:
        loud = np.flatnonzero(np.abs(audio) > 0.02)
        with self._lock:
            self._marks.append(self._queued + int(loud[-1]) if loud.size else self._queued)
            self._queued += len(audio)
            self._audio = np.concatenate([self._audio, audio])

    def read(self, timeout: float | None = None):
        return self._queue.get(timeout=timeout)

    def close(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        start = time.perf_counter()
        count = 0
        while not self._stop.is_set():
            count += 1
            target = start + count * BLOCK / 16_000
            delay = target - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            with self._lock:
                block, self._audio = self._audio[:BLOCK], self._audio[BLOCK:]
                self._fed += block.size
                while self._marks and self._marks[0] < self._fed:
                    self._marks.popleft()
                    self.speech_ends.append(time.perf_counter())
            if block.size < BLOCK:
                block = np.concatenate([block, np.zeros(BLOCK - block.size, dtype=np.float32)])
            try:
                self._queue.put_nowait((time.perf_counter(), block))
            except queue.Full:
                pass


class GainSink:
    def __init__(self, player: Player, gain: float) -> None:
        self.player, self.gain = player, gain

    def play(self, audio: np.ndarray, protected: bool = False) -> None:
        self.player.play(audio * self.gain, protected=protected)


class QuietUI:
    def state(self, name): pass
    def user_partial(self, text): pass
    def user_final(self, text): pass
    def agent_start(self): pass
    def agent_delta(self, text): pass
    def turn_done(self, stats): pass


def load_commands(folder: Path) -> list[tuple[str, np.ndarray]]:
    records = {}
    for line in (folder / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            records[record["file"]] = record
    commands = []
    for record in sorted(records.values(), key=lambda r: r["file"]):
        with wave.open(str(folder / record["file"]), "rb") as file:
            audio = np.frombuffer(file.readframes(file.getnframes()), dtype=np.int16).astype(np.float32) / 32768
        commands.append((record["text"], audio))
        FINAL_KEYS[record["text"]] = record.get("final_key")
    return commands


FINAL_KEYS: dict[str, str | None] = {}  # entity bench: text that only the last group contains


def with_mid_pause(audio: np.ndarray, pause_s: float) -> np.ndarray | None:
    """Insert `pause_s` of silence at a word boundary in the middle of the sentence (the
    quietest 60 ms between 35% and 65% of the speech). None if the sentence is too short."""
    loud = np.flatnonzero(np.abs(audio) > 0.02)
    if loud.size == 0:
        return None
    start, end = loud[0], loud[-1]
    lo, hi, win = start + int((end - start) * 0.35), start + int((end - start) * 0.65), 960
    if hi - lo < win * 2:
        return None
    energy = [(float(np.sqrt(np.mean(audio[i:i + win] ** 2))), i + win // 2) for i in range(lo, hi - win, 160)]
    cut = min(energy)[1]
    return np.concatenate([audio[:cut], np.zeros(int(pause_s * 16_000), dtype=np.float32), audio[cut:]])


def pct(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turns", type=int, default=10)
    parser.add_argument("--minutes", type=float, default=0.0)
    parser.add_argument("--first-words", type=int, default=6, help="max words in the first clause")
    parser.add_argument("--no-nudge", action="store_true")
    parser.add_argument("--folder", default="synthetic")
    parser.add_argument("--gap", type=float, default=1.5, help="seconds of silence before each command")
    parser.add_argument("--play", action="store_true")
    parser.add_argument("--label", default="")
    parser.add_argument("--join", type=int, default=None, help="join window ms (default: settings)")
    parser.add_argument("--no-smart-turn", action="store_true")
    parser.add_argument("--no-speculate", action="store_true")
    parser.add_argument("--pause-test", action="store_true",
                        help="insert a mid-sentence pause in each command to measure cut-offs (M4)")
    parser.add_argument("--pause-ms", type=int, default=800)
    args = parser.parse_args()
    from config.settings import load_settings as _settings
    from metrics.system_check import preflight

    _s = _settings()
    preflight(llm_url=_s.llm_url, keep_model=_s.llm_model)
    settings = load_settings()
    commands = load_commands(Path("bench/data/commands") / args.folder)
    if args.pause_test:
        commands = [(text, paused) for text, audio in commands
                    if len(text.split()) >= 5 and (paused := with_mid_pause(audio, args.pause_ms / 1000)) is not None]
    turn_detector = None
    if not args.no_smart_turn and settings.smart_turn:
        from voice.turn_detector import SmartTurn

        turn_detector = SmartTurn(settings.models_dir / "smart_turn" / "smart-turn-v3.2-cpu.onnx",
                                  threshold=settings.smart_turn_threshold)
    join_ms = args.join if args.join is not None else settings.join_window_ms

    stt = streaming_from_settings(settings)
    references = {text: stt.final_engine.transcribe(audio) for text, audio in commands if FINAL_KEYS.get(text)}
    tts = kokoro_from_settings(settings)
    tts.warm_up()
    builder = PromptBuilder.from_file(settings.system_prompt_file, settings.llm_num_ctx, settings.llm_max_tokens)
    llm = OllamaLLM(settings.llm_url, settings.llm_model, settings.llm_num_ctx, settings.llm_max_tokens)
    llm.warm_up(builder.warm_up_messages())
    player = Player(sample_rate=24_000, device=settings.speaker_device)
    player.start()
    mic = FileMic()
    latency = LatencyLog(settings.latency_log, run_id=f"conv-{args.label or 'default'}-{int(time.time())}")
    frontend = AudioFrontEnd(mic, SileroVAD(threshold=settings.vad_threshold, start_ms=settings.vad_start_ms,
                                            end_ms=settings.vad_end_ms),
                             stt, pre_roll_ms=settings.pre_roll_ms, join_window_ms=join_ms,
                             latency=latency, turn_detector=turn_detector,
                             max_wait_ms=settings.smart_turn_max_wait_ms,
                             entity_wait_ms=settings.entity_wait_ms, entity_max_ms=settings.entity_max_ms)
    deadline = time.perf_counter() + args.minutes * 60 if args.minutes else None
    total = 10**6 if deadline else args.turns
    said = {"count": 0}
    said_texts: list[str] = []

    def next_command() -> None:
        if said["count"] >= total or (deadline and time.perf_counter() > deadline):
            return
        text, audio = commands[said["count"] % len(commands)]
        said["count"] += 1
        said_texts.append(text)
        mic.say(np.concatenate([np.zeros(int(args.gap * 16_000), dtype=np.float32), audio]))

    def on_state(name: str) -> None:
        if name == "listening":
            next_command()

    orchestrator = Orchestrator(
        frontend, llm, builder, Memory(), tts, player, latency=latency,
        warmer=None if args.no_nudge else GpuWarmer(),
        sink=GainSink(player, 1.0 if args.play else 0.0), ui=QuietUI(),
        chunker_factory=lambda: ClauseChunker(first_max_words=args.first_words), on_state=on_state,
        speculate=not args.no_speculate)

    async def run() -> list:
        task = asyncio.create_task(orchestrator.run(max_turns=None if deadline else args.turns))
        while not task.done():
            await asyncio.sleep(0.2)
            if deadline and time.perf_counter() > deadline + 30:
                orchestrator._stop.set()
        return await task

    started = time.perf_counter()
    turns = asyncio.run(run())
    elapsed = time.perf_counter() - started
    orchestrator.close()
    mic.close()
    player.close()
    latency.close()

    stages = [("heard", "speech_end", "playback_start"), ("STT final", "speech_end", "stt_final"),
              ("join wait", "stt_final", "turn_commit"), ("LLM 1st token", "turn_commit", "llm_first_token"),
              ("TTS 1st audio", "llm_first_token", "tts_first_audio"),
              ("queue->play", "tts_first_audio", "playback_start")]
    label = args.label or (f"join={join_ms} smart_turn={'off' if turn_detector is None else 'on'} "
                           f"speculate={'off' if args.no_speculate else 'on'}{' PAUSE-TEST' if args.pause_test else ''}")
    print(f"\n== {label}: {len(turns)} turns in {elapsed / 60:.1f} min")
    for i, turn in enumerate(turns, 1):
        heard = turn.ms("speech_end", "playback_start")
        print(f"  {i:2d}. heard {heard:5.0f} ms | You: {turn.user_text[:48]!r} -> {turn.answer[:50]!r}"
              + (f" | ERROR {turn.error}" if turn.error else ""))
    print("  stage                p50      p95      p99")
    medians = {}
    for name, a, b in stages:
        values = [v for t in turns if (v := t.ms(a, b)) is not None]
        medians[name] = pct(values, 50)
        print(f"  {name:<16} {pct(values, 50):6.0f} ms {pct(values, 95):6.0f} ms {pct(values, 99):6.0f} ms")
    spec_turns = [t for t in turns if t.speculative]
    spec_tts = [v for t in spec_turns if (v := t.ms("llm_first_token", "tts_first_audio")) is not None]
    print(f"  speculation: {orchestrator.spec_started} started, {orchestrator.spec_cancelled} cancelled "
          f"(reopen rate {orchestrator.spec_cancelled / max(1, orchestrator.spec_started):.0%}); "
          f"{len(spec_turns)}/{len(turns)} answers were prepared early; "
          f"TTS 1st audio during speculation p50 {pct(spec_tts, 50):.0f} ms, p95 {pct(spec_tts, 95):.0f} ms")
    from metrics.wer import normalize  # "3.5" and "three point five" count the same

    # A cut-off is a turn committed while the user was still speaking (timing, from the file mic).
    # Words missing from a turn that was committed after the speech ended are an STT loss instead.
    ends = mic.speech_ends
    cutoffs = [(said, t.user_text) for i, (said, t) in enumerate(zip(said_texts, turns))
               if i < len(ends) and t.commit < ends[i]]
    lost = [(said, t.user_text) for i, (said, t) in enumerate(zip(said_texts, turns))
            if not (i < len(ends) and t.commit < ends[i])
            and is_cut_off(said, t.user_text, FINAL_KEYS.get(said), normalize, references.get(said))]
    misheard = [said for said, ref in references.items() if compact(FINAL_KEYS[said]) not in compact(ref)]
    if misheard:
        print(f"  recognition misses (the one-shot decode lacks the last group too; judged on its last words): "
              f"{len(misheard)}/{len(references)}")
    print(f"  cut-offs (turn committed while still speaking): {len(cutoffs)}/{len(turns)} "
          f"({len(cutoffs) / max(1, len(turns)):.0%})")
    for said, heard in cutoffs[:5]:
        print(f"      said {said!r} -> answered {heard!r}")
    print(f"  words lost by streaming STT (committed after the speech ended): {len(lost)}/{len(turns)}")
    for said, heard in lost[:5]:
        print(f"      said {said!r} -> heard {heard!r}")
    misses = [t for t in turns if t.prompt_tokens - t.prompt_cached > 100]
    print(f"  prompt cache: {len(turns) - len(misses)}/{len(turns)} hits"
          + (f"; misses at turns {[turns.index(t) + 1 for t in misses]}" if misses else ""))
    print(f"  slow LLM first tokens (> {orchestrator.slow_token_ms:.0f} ms): {len(orchestrator.slow_tokens)}")
    for record in orchestrator.slow_tokens:
        print(f"      {record['ttft_ms']} ms: {'; '.join(record['causes'])}")
    heard = [v for t in turns if (v := t.ms("speech_end", "playback_start")) is not None]
    dist = distribution(heard)
    print(f"  heard distribution over {len(heard)} turns: {format_distribution(dist)}"
          + ("  (p99 needs >= 100 turns to be meaningful)" if len(heard) < 100 else ""))
    slow = sorted(((v, i) for i, t in enumerate(turns) if (v := t.ms("speech_end", "playback_start")) is not None
                   and v >= dist.get("p95", float("inf"))), reverse=True)
    outliers = [{"turn": i + 1, "heard_ms": round(v), "text": turns[i].user_text[:60], "cause": explain(turns[i], medians)}
                for v, i in slow]
    print(f"  outliers (>= p95, {len(outliers)}):")
    for o in outliers:
        print(f"      turn {o['turn']}: {o['heard_ms']} ms {o['text']!r} -> {o['cause']}")
    mode = "pause" if args.pause_test else ("entity" if args.folder == "entity" else "normal")
    summary = {
        "label": label, "mode": mode, "pause_ms": args.pause_ms if args.pause_test else 0,
        "join_ms": join_ms, "smart_turn": turn_detector is not None, "turns": len(turns),
        "M1_p50_ms": round(pct(heard, 50)), "M1_p95_ms": round(pct(heard, 95)),
        "M1_p99_ms": round(pct(heard, 99)), "distribution_ms": {k: round(v) for k, v in dist.items()},
        "outliers": outliers,
        "M4_cutoff_rate": round(len(cutoffs) / max(1, len(turns)), 3),
        "stt_lost_rate": round(len(lost) / max(1, len(turns)), 3),
        "reopen_rate": round(orchestrator.spec_cancelled / max(1, orchestrator.spec_started), 3),
        "cache_hit_rate": round((len(turns) - len(misses)) / max(1, len(turns)), 3),
        "slow_first_tokens": len(orchestrator.slow_tokens),
        "tts_first_audio_p50_ms": round(pct(spec_tts, 50)) if spec_tts else None,
        "underflows": player.underflows, "gaps": player.starved_blocks,
    }
    out = settings.latency_log.parent / "scorecard"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"latency-{summary['mode']}-{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(summary, indent=2))
    print(f"  audio: {player.underflows} underflows, {player.starved_blocks} gaps; "
          f"mic blocks dropped: 0 (file mic); GPU nudges: "
          f"{orchestrator.warmer.kicks if orchestrator.warmer else 0}")


if __name__ == "__main__":
    main()
