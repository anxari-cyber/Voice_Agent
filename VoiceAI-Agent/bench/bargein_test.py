"""Barge-in bench (plan 1b steps 3 + 4): echo cancellation, interruptions, backchannels.

The real pipeline (VAD, Parakeet, Smart Turn, Qwen, Kokoro, echo canceller, orchestrator) runs in
real time against a simulated room: the player is driven by a fake sound card clock, and what
it plays comes back into the mic like it does from laptop speakers (output + input latency,
reverb, a small loudspeaker's distortion, louder than the user) or Bluetooth earbuds (~150 ms
delay, little leakage). The user's voice (bench/make_bargein_set.py, another Kokoro voice) is
mixed in at known moments, so the true stop latency is known:
    stop = (first silent block at the speaker + output latency) - (first sample of the user's voice)

Phases: protected segment, 20 interruptions (stop < 150 ms, follow-up answer correct, memory =
only what was heard), backchannels + coughs/clicks/knock (Nexa resumes), then N minutes of Nexa
talking with nobody interrupting (self-interruptions must be 0).

Usage: python -m bench.bargein_test [--profile laptop|earbuds] [--self-minutes 5] [--no-aec]
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import queue
import re
import threading
import time
import wave
from collections import deque
from pathlib import Path

import numpy as np

from agent.llm import OllamaLLM
from agent.memory import Memory
from agent.prompt import PromptBuilder
from config.settings import load_settings
from metrics.latency import LatencyLog
from pipeline.chunker import ClauseChunker
from pipeline.orchestrator import AudioFrontEnd, ConsoleUI, Orchestrator
from voice.gpu_warm import GpuWarmer
from voice.playback import Player
from voice.resample import StatefulResampler
from voice.stt import streaming_from_settings
from voice.tts import kokoro_from_settings
from voice.vad import SileroVAD

FOLDER = Path("bench/data/bargein")
BLOCK_S = 0.02
PROFILES = {
    # out/in latency (ms), echo gain (relative to Nexa's level), reverb tail (ms), distortion
    "laptop": {"out_ms": 20, "in_ms": 20, "acoustic_ms": 1, "gain": 1.6, "tail_ms": 180, "distort": True},
    # same laptop at a lower volume / user closer to the mic: echo ~2 dB below the user
    "laptop-low": {"out_ms": 20, "in_ms": 20, "acoustic_ms": 1, "gain": 0.8, "tail_ms": 180, "distort": True},
    "earbuds": {"out_ms": 150, "in_ms": 30, "acoustic_ms": 0, "gain": 0.04, "tail_ms": 20, "distort": False},
}


class ScriptedStream:
    def __init__(self, text: str) -> None:
        self.text, self.stats, self._cancelled = text, {}, False

    def __iter__(self):
        from agent.llm import Delta

        for word in self.text.split(" "):
            if self._cancelled:
                return
            yield Delta(content=word + " ")
            time.sleep(0.01)
        yield Delta(done=True)

    def cancel(self) -> None:
        self._cancelled = True


class QuietUI(ConsoleUI):
    def state(self, name: str) -> None: ...
    def user_partial(self, text: str) -> None: ...
    def user_final(self, text: str) -> None: ...
    def agent_start(self) -> None: ...
    def agent_delta(self, text: str) -> None: ...
    def turn_done(self, stats) -> None: ...


class Room:
    """The acoustic path speaker -> mic, plus the user's voice and room noise."""

    def __init__(self, profile: dict, seed: int = 3) -> None:
        self.profile = profile
        rng = np.random.default_rng(seed)
        self.rng = rng
        n = max(1, 16 * profile["tail_ms"])
        rir = rng.standard_normal(n) * np.exp(-np.arange(n) / (n / 5)) * 0.25
        rir[0] = 1.0
        self.rir = (rir / np.sqrt(np.sum(rir ** 2))).astype(np.float32)
        self._tail = np.zeros(len(self.rir) - 1, dtype=np.float32)
        delay_blocks = round((profile["out_ms"] + profile["acoustic_ms"]) / 20)
        self._air: deque[np.ndarray] = deque([np.zeros(480, dtype=np.float32)] * delay_blocks)
        self._lock = threading.Lock()
        self._resampler = StatefulResampler(24_000, 16_000)
        self.echo_energy = self.near_energy = 0.0
        self.echo_samples = self.near_samples = 0

    def render(self, block24: np.ndarray) -> None:
        with self._lock:
            self._air.append(block24.astype(np.float32))

    def echo(self) -> np.ndarray:
        with self._lock:
            block = self._air.popleft() if self._air else np.zeros(480, dtype=np.float32)
        x = self._resampler.process(block)
        if len(x) != 320:
            x = np.resize(x, 320)
        y = np.convolve(x, self.rir)
        y[: len(self._tail)] += self._tail
        out, self._tail = y[:320], y[320:].copy()
        out = out * self.profile["gain"]
        if self.profile["distort"]:
            out = np.tanh(out * 1.5) / 1.5
        if np.abs(out).max() > 0.005:
            self.echo_energy += float(np.sum(out ** 2))
            self.echo_samples += len(out)
        return out.astype(np.float32)


class SimSpeaker(Player):
    """The real Player, driven by a fake sound card clock (20 ms blocks at 24 kHz)."""

    def __init__(self, room: Room) -> None:
        super().__init__(sample_rate=24_000)
        self.room = room
        self._run_flag = threading.Event()

    def start(self) -> None:
        class FakeStream:
            latency = self.room.profile["out_ms"] / 1000

            def stop(self) -> None: ...
            def close(self) -> None: ...

        self._stream = FakeStream()
        self.stream_rate = 24_000
        self._run_flag.set()
        threading.Thread(target=self._clock, name="sim-speaker", daemon=True).start()

    def close(self) -> None:
        self._run_flag.clear()
        self._stream = None

    def _clock(self) -> None:
        tick = time.perf_counter()
        while self._run_flag.is_set():
            tick += BLOCK_S
            delay = tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            out = np.zeros((480, 1), dtype=np.float32)
            self._callback(out, 480, None, None)
            self.room.render(out[:, 0].copy())


class SimMic:
    """20 ms blocks at 16 kHz: echo + the user's voice + noise, delivered after the input latency."""

    def __init__(self, room: Room) -> None:
        self.room = room
        self._near = np.zeros(0, dtype=np.float32)
        self._lock = threading.Lock()
        self._blocks: queue.Queue = queue.Queue()
        self._delay: deque = deque()
        self._stop = threading.Event()
        self.onsets: list[float] = []  # air time of the first sample of each say()
        self._pending_onsets: deque[int] = deque()  # sample offsets in _near of the next onsets
        self.dropped_blocks = 0
        threading.Thread(target=self._run, name="sim-mic", daemon=True).start()

    def say(self, audio: np.ndarray) -> None:
        loud = np.flatnonzero(np.abs(audio) > 0.02)
        with self._lock:
            self._pending_onsets.append(len(self._near) + (int(loud[0]) if loud.size else 0))
            self._near = np.concatenate([self._near, audio.astype(np.float32)])

    @property
    def busy(self) -> bool:
        with self._lock:
            return len(self._near) > 0

    def read(self, timeout: float | None = None):
        return self._blocks.get(timeout=timeout)

    def drain(self) -> None:
        while True:
            try:
                self._blocks.get_nowait()
            except queue.Empty:
                return

    def close(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        tick = time.perf_counter()
        in_blocks = round(self.room.profile["in_ms"] / 20)
        while not self._stop.is_set():
            tick += BLOCK_S
            delay = tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            now = time.perf_counter()
            block = self.room.echo()
            with self._lock:
                near, self._near = self._near[:320], self._near[320:]
                while self._pending_onsets and self._pending_onsets[0] < 320:
                    offset = self._pending_onsets.popleft()
                    self.onsets.append(now - BLOCK_S + offset / 16_000)
                self._pending_onsets = deque(o - 320 for o in self._pending_onsets)
            if near.size:
                block[: near.size] += near
                if np.abs(near).max() > 0.02:
                    self.room.near_energy += float(np.sum(near ** 2))
                    self.room.near_samples += near.size
            block += self.room.rng.standard_normal(320).astype(np.float32) * 0.002
            self._delay.append((now, block))
            if len(self._delay) > in_blocks:
                self._blocks.put(self._delay.popleft())


def load(name: str) -> np.ndarray:
    with wave.open(str(FOLDER / "clips" / name), "rb") as file:
        return np.frombuffer(file.readframes(file.getnframes()), dtype=np.int16).astype(np.float32) / 32768


def has_any(text: str, words: list[str]) -> bool:
    low = text.lower()
    return any(re.search(rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])", low) for w in words)


async def wait_for(condition, timeout: float, poll: float = 0.02) -> bool:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if condition():
            return True
        await asyncio.sleep(poll)
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=sorted(PROFILES), default="laptop")
    parser.add_argument("--self-minutes", type=float, default=5.0)
    parser.add_argument("--interruptions", type=int, default=20)
    parser.add_argument("--no-aec", action="store_true", help="baseline: no echo cancellation")
    parser.add_argument("--skip", default="", help="comma list of phases to skip: protected,interrupt,backchannel,noise,self")
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    skip = set(filter(None, args.skip.split(",")))
    try:
        ctypes.windll.winmm.timeBeginPeriod(1)  # 1 ms sleeps for the fake sound card clocks
    except (AttributeError, OSError):
        pass

    data = json.loads((FOLDER / "set.json").read_text(encoding="utf-8"))
    settings = load_settings()
    profile = PROFILES[args.profile]
    stt = streaming_from_settings(settings)
    tts = kokoro_from_settings(settings)
    tts.warm_up()
    builder = PromptBuilder.from_file(settings.system_prompt_file, settings.llm_num_ctx, settings.llm_max_tokens)
    llm = OllamaLLM(settings.llm_url, settings.llm_model, settings.llm_num_ctx, settings.llm_max_tokens)
    llm.warm_up(builder.warm_up_messages())
    turn_detector = None
    if settings.smart_turn:
        from voice.turn_detector import SmartTurn

        turn_detector = SmartTurn(settings.models_dir / "smart_turn" / "smart-turn-v3.2-cpu.onnx",
                                  threshold=settings.smart_turn_threshold)

    room = Room(profile)
    player = SimSpeaker(room)
    player.start()
    mic = SimMic(room)
    source, canceller = mic, None
    if not args.no_aec:
        from voice.aec import EchoCancelledSource, EchoCanceller

        canceller = EchoCanceller(delay_hint_ms=profile["out_ms"] + profile["in_ms"],
                                  noise_suppression=settings.aec_noise_suppression, warmup_s=settings.aec_warmup_s)
        player.on_played = canceller.feed_reverse
        source = EchoCancelledSource(mic, canceller)
    label = args.label or f"{args.profile}{' no-aec' if args.no_aec else ''}"
    latency = LatencyLog(settings.latency_log, run_id=f"bargein-{label}-{int(time.time())}")
    frontend = AudioFrontEnd(source, SileroVAD(threshold=settings.vad_threshold, start_ms=settings.vad_start_ms,
                                               end_ms=settings.vad_end_ms),
                             stt, pre_roll_ms=settings.pre_roll_ms, join_window_ms=settings.join_window_ms,
                             latency=latency, turn_detector=turn_detector, min_speech_ms=settings.min_speech_ms,
                             max_wait_ms=settings.smart_turn_max_wait_ms, entity_wait_ms=settings.entity_wait_ms,
                             entity_max_ms=settings.entity_max_ms, bargein=True)
    memory = Memory()
    orchestrator = Orchestrator(frontend, llm, builder, memory, tts, player, latency=latency, warmer=GpuWarmer(),
                                ui=QuietUI(), chunker_factory=ClauseChunker, speculate=settings.speculate,
                                bargein=True, canceller=canceller, backchannel_max_ms=settings.backchannel_max_ms,
                                vad_end_ms=settings.vad_end_ms)
    pauses: list[float] = []  # perf time of each first silent block after a pause
    record = player.on_event

    def tee(name: str, at: float) -> None:
        if name == "playback_paused":
            pauses.append(at)
        record(name, at)

    player.on_event = tee
    report: dict = {"label": label, "profile": args.profile, "aec": not args.no_aec}

    def idle() -> bool:
        return orchestrator._current is None and orchestrator.state == "listening" and not mic.busy

    def speaking() -> bool:
        return orchestrator._current is not None and player.played_samples > 0

    async def ask(clip: dict) -> bool:
        await wait_for(idle, 60)
        await asyncio.sleep(0.6)
        mic.say(load(clip["file"]))
        return await wait_for(speaking, 25)

    async def finish(timeout: float = 90) -> bool:
        """Idle for 2 s in a row (longer than any join wait): the exchange is over."""
        deadline = time.perf_counter() + timeout
        quiet_since = None
        while time.perf_counter() < deadline:
            if idle():
                quiet_since = quiet_since or time.perf_counter()
                if time.perf_counter() - quiet_since >= 2.0:
                    return True
            else:
                quiet_since = None
            await asyncio.sleep(0.05)
        return False

    def messages() -> list[dict]:
        return [t.as_message() for t in memory.turns]

    async def scenario() -> None:
        stats = orchestrator.barge_stats
        # warm-up answer: the echo canceller converges on Nexa's first seconds of speech
        await ask(data["long_asks"][-1])
        await finish()

        if "protected" not in skip:
            prot = data["protected"]
            worker = orchestrator.worker

            def in_protected() -> bool:
                played = player.played_samples
                return any(c.protected and c.start_sample <= played < c.start_sample + max(c.samples, 1)
                           for c in list(worker.clauses))

            # The model often refuses to repeat an account number, so this one answer is scripted:
            # the protection is decided on the spoken clause, wherever its text came from.
            real_stream = llm.stream
            llm.stream = lambda messages, tools=None: ScriptedStream(
                "Sure. Your account number is 4012 8888 8888 1881. Please check it carefully before you use it.")
            await ask(prot["asks"][0])
            hit = await wait_for(in_protected, 15)
            llm.stream = real_stream
            deferred = stats.deferred
            if hit:
                mic.say(load(prot["interrupt"]["file"]))
            await finish()
            msgs = messages()
            heard = next((m["content"] for m in reversed(msgs) if m["role"] == "assistant"), "")
            report["protected"] = {"in_protected_clause": hit, "deferred": stats.deferred - deferred,
                                   "number_heard_in_full": "1881" in heard.replace(" ", "")[-40:] or "1881" in heard,
                                   "heard": heard[-120:]}

        results = []
        if "interrupt" not in skip:
            for case in data["interruptions"][: args.interruptions]:
                turns_before = len(orchestrator.turns)
                started = await ask(case["ask"])
                # at most 1.5 s in: some answers are only ~2 s long
                after_s = min(case["after_s"], 1.5)
                await wait_for(lambda after=after_s: player.played_seconds >= after, 20)
                n_pauses, n_onsets, n_stops = len(pauses), len(mic.onsets), len(stats.stop_ms)
                mic.say(load(case["interrupt"]["file"]))
                await wait_for(lambda n=n_onsets: len(mic.onsets) > n, 2)
                await wait_for(lambda n=n_pauses: len(pauses) > n, 3)
                onset = mic.onsets[n_onsets] if len(mic.onsets) > n_onsets else None
                # M5: VAD speech start -> silence at the speaker (+ output latency); and from the
                # very first sample of the user's voice (includes the VAD's own detection time)
                stop_ms = (stats.stop_ms[n_stops] + profile["out_ms"]) if len(stats.stop_ms) > n_stops else None
                sound_ms = ((pauses[n_pauses] + profile["out_ms"] / 1000 - onset) * 1000
                            if onset is not None and len(pauses) > n_pauses else None)
                await finish()
                new = orchestrator.turns[turns_before:]
                cut, follow = (new[0], new[-1]) if len(new) >= 2 else (new[0] if new else None, None)
                heard = ""
                msgs = messages()
                for i, message in enumerate(msgs):  # the assistant reply right after the ask
                    if message["role"] == "user" and cut is not None and message["content"] == cut.user_text:
                        nxt = msgs[i + 1] if i + 1 < len(msgs) else None
                        heard = nxt["content"] if nxt and nxt["role"] == "assistant" else ""
                full = cut.answer if cut else ""
                ok_answer = follow is not None and (not case["expect"] or has_any(follow.answer, case["expect"]))
                results.append({
                    "ask": case["ask"]["text"], "interrupt": case["interrupt"]["text"], "started": started,
                    "stop_ms": None if stop_ms is None else round(stop_ms),
                    "stop_from_sound_ms": None if sound_ms is None else round(sound_ms),
                    "interrupted": bool(cut and cut.interrupted),
                    "heard_words": len(heard.split()), "generated_words": len(full.split()),
                    "memory_only_heard": bool(cut) and len(heard) <= len(full) and (len(heard) < len(full) or not full),
                    "follow_user": follow.user_text if follow else "", "follow_answer": follow.answer[:100] if follow else "",
                    "answer_ok": ok_answer,
                })
                r = results[-1]
                r["turns"] = [(t.user_text[:40], t.answer[:40], t.interrupted) for t in new]
                print(f"      turns: {r['turns']}", flush=True)
                print(f"  int: stop {r['stop_ms']} ms (from 1st sound {r['stop_from_sound_ms']}) | interrupted {r['interrupted']} | heard {r['heard_words']}/"
                      f"{r['generated_words']} words | follow {r['follow_user'][:40]!r} -> {r['follow_answer'][:60]!r} "
                      f"{'OK' if ok_answer else 'WRONG'}", flush=True)
        report["interruptions"] = results

        resumes = []
        for phase, clips in (("backchannel", data["backchannels"]), ("noise", data["noises"])):
            if phase in skip:
                continue
            for i, clip in enumerate(clips):
                turns_before = len(orchestrator.turns)
                interrupts = stats.interrupts
                await ask(data["backchannel_asks"][i % len(data["backchannel_asks"])])
                await wait_for(lambda: player.played_seconds >= 2.0, 20)
                n_pauses = len(pauses)
                paused_s = 0.0
                mic.say(load(clip["file"]))
                t0 = time.perf_counter()
                while time.perf_counter() - t0 < 2.5:  # how long was Nexa silent?
                    await asyncio.sleep(0.02)
                    if player.paused:
                        paused_s += 0.02
                await finish()
                new = orchestrator.turns[turns_before:]
                resumes.append({"phase": phase, "clip": clip["text"] or clip["file"], "seconds": clip["seconds"],
                                "kept_talking": stats.interrupts == interrupts and len(new) == 1
                                and not new[0].interrupted,
                                "paused": len(pauses) > n_pauses, "silent_s": round(paused_s, 2),
                                "answered_it": len(new) > 1})
                r = resumes[-1]
                print(f"  {phase}: {r['clip']!r} ({r['seconds']} s): kept talking {r['kept_talking']}, "
                      f"silent {r['silent_s']} s", flush=True)
        report["resumes"] = resumes

        if "self" not in skip and args.self_minutes > 0:
            before = (stats.pauses, stats.interrupts, stats.echo_hits, stats.early, len(orchestrator.turns))
            asks, i = 0, 0
            talked = 0.0
            while talked < args.self_minutes * 60:  # minutes of Nexa actually talking
                await ask(data["long_asks"][i % len(data["long_asks"])])
                i += 1
                asks += 1
                await finish(150)
                talked += player.played_seconds
            report["self"] = {"minutes": args.self_minutes, "asks": asks, "nexa_talked_s": round(talked),
                              "self_pauses": stats.pauses - before[0], "self_interrupts": stats.interrupts - before[1],
                              "echo_hits": stats.echo_hits - before[2], "early_pauses": stats.early - before[3],
                              "extra_turns": len(orchestrator.turns) - before[4] - asks}
            print(f"  self: {report['self']}", flush=True)
        orchestrator._stop.set()

    async def run() -> None:
        task = asyncio.create_task(orchestrator.run())

        def crashed(t: asyncio.Task) -> None:
            if not t.cancelled() and t.exception() is not None:
                import traceback

                traceback.print_exception(t.exception())
                print("ORCHESTRATOR CRASHED", flush=True)

        task.add_done_callback(crashed)
        await scenario()
        await task

    started = time.perf_counter()
    asyncio.run(run())
    orchestrator.close()
    mic.close()
    player.close()
    latency.close()

    stops = [r["stop_ms"] for r in report.get("interruptions", []) if r["stop_ms"] is not None]
    sounds = [r["stop_from_sound_ms"] for r in report.get("interruptions", []) if r["stop_from_sound_ms"] is not None]
    ints = report.get("interruptions", [])
    report["summary"] = {
        "minutes": round((time.perf_counter() - started) / 60, 1),
        "echo_to_user_db": round(10 * np.log10((room.echo_energy / max(1, room.echo_samples))
                                               / max(1e-12, room.near_energy / max(1, room.near_samples))), 1),
        "aec_delay_ms": canceller.delay_ms if canceller else None,
        "stopped": f"{sum(r['interrupted'] for r in ints)}/{len(ints)}",
        "stop_under_150": f"{sum(1 for s in stops if s < 150)}/{len(ints)}",
        "stop_ms_p50": round(float(np.percentile(stops, 50))) if stops else None,
        "stop_ms_max": max(stops) if stops else None,
        "from_sound_ms_p50": round(float(np.percentile(sounds, 50))) if sounds else None,
        "from_sound_ms_max": max(sounds) if sounds else None,
        "answers_ok": f"{sum(r['answer_ok'] for r in ints)}/{len(ints)}",
        "memory_only_heard": f"{sum(r['memory_only_heard'] for r in ints)}/{len(ints)}",
        "kept_talking": f"{sum(r['kept_talking'] for r in report.get('resumes', []))}/{len(report.get('resumes', []))}",
        "barge_stats": orchestrator.barge_stats.summary(),
    }
    print(json.dumps(report["summary"], indent=1))
    out = Path("logs/scorecard")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"bargein-{label.replace(' ', '-')}-{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(
        json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
