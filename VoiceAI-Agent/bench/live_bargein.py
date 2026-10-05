"""Real-voice barge-in test (plan 1b step 4): run Nexa normally, record everything, report at Ctrl+C.

Records the raw mic, the echo-cancelled mic and the exact audio Nexa played, next to the latency
log. At the end it finds every time you really spoke while Nexa was talking (VAD on the raw
mic; each segment transcribed so Nexa's own voice leaking into the mic is recognised as echo)
and matches it with the barge-in events:
- caught / missed interruptions, stop time (VAD start -> speaker silent, and from your first sound)
- backchannels / coughs that let Nexa go on, self-interruptions (a pause with nobody speaking)
Writes logs/live/<time>/ (report.json, report.md, mic_raw.wav, mic_aec.wav, speaker.wav).

Usage: python -m bench.live_bargein   (Ctrl+C to stop)   [--seconds N to stop by itself]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
import wave
from pathlib import Path

import numpy as np

SR = 16_000


def save_wav(path: Path, audio: np.ndarray, rate: int = SR) -> None:
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())


class Recorder:
    def __init__(self) -> None:
        self.raw: list[tuple[float, np.ndarray]] = []  # (arrival time, 16 kHz block)
        self.clean: list[np.ndarray] = []
        self.played: list[tuple[float, np.ndarray, int]] = []  # (callback time, block, rate)
        self.lock = threading.Lock()

    def timeline(self) -> tuple[np.ndarray, np.ndarray]:
        """Raw mic samples and the perf_counter time of each block's first sample."""
        audio = np.concatenate([b for _, b in self.raw]) if self.raw else np.zeros(0, np.float32)
        starts = np.array([t - len(b) / SR for t, b in self.raw])
        return audio, starts


def segments(audio: np.ndarray, starts: np.ndarray, sizes: np.ndarray) -> list[tuple[float, float]]:
    """Speech segments of the raw mic as (start, end) perf_counter times."""
    from voice.vad import SileroVAD

    vad = SileroVAD(threshold=0.5, start_ms=64, end_ms=300)
    offsets = np.concatenate([[0], np.cumsum(sizes)])

    def at(sample: int) -> float:
        k = int(np.searchsorted(offsets, sample, side="right") - 1)
        k = min(max(k, 0), len(starts) - 1)
        return float(starts[k] + (sample - offsets[k]) / SR)

    out, begin = [], None
    for event in vad.process(audio):
        if event.kind == "speech_start":
            begin = event.sample
        elif begin is not None:
            out.append((at(begin), at(event.sample)))
            begin = None
    return out


def playing_intervals(played: list[tuple[float, np.ndarray, int]]) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for t, block, rate in played:
        if np.abs(block).max() < 0.005:
            continue
        start = t - len(block) / rate
        if out and start - out[-1][1] < 0.3:
            out[-1][1] = t
        else:
            out.append([start, t])
    return [(a, b) for a, b in out]


def analyse(rec: Recorder, events: list[dict], turns, stt, folder: Path) -> dict:
    from pipeline.bargein import echo_similarity

    audio, starts = rec.timeline()
    sizes = np.array([len(b) for _, b in rec.raw])
    speech = segments(audio, starts, sizes) if len(audio) else []
    playing = playing_intervals(rec.played)
    answers = " ".join(t.answer for t in turns)
    offsets = np.concatenate([[0], np.cumsum(sizes)])

    def clip(a: float, b: float) -> np.ndarray:
        i = int(np.searchsorted(starts, a) - 1)
        j = int(np.searchsorted(starts, b))
        i, j = max(i, 0), min(j, len(starts) - 1)
        return audio[offsets[i] : offsets[j + 1]]

    def overlaps_nexa(a: float) -> bool:
        return any(p0 + 0.15 <= a <= p1 for p0, p1 in playing)

    starts_ev = [e for e in events if e["event"] == "bargein_start"]
    stops_ev = [e for e in events if e["event"] == "bargein_stop"]
    decisions = [e for e in events if e["event"] == "bargein_decision"]
    over, used = [], set()
    for a, b in speech:
        if not overlaps_nexa(a):
            continue
        text = stt.transcribe(clip(a, b)) if stt is not None else ""
        echo = len(text.split()) >= 2 and echo_similarity(text, answers) >= 0.7
        barge = next((e for e in starts_ev if a - 0.3 <= e["t"] <= a + 1.5 and id(e) not in used), None)
        if barge is not None:
            used.add(id(barge))
        stop = next((e for e in stops_ev if barge is not None and e["t"] >= barge["t"]), None)
        decision = next((e for e in decisions if barge is not None and e["t"] >= barge["t"]), None)
        over.append({
            "at_s": round(a - starts[0], 1), "seconds": round(b - a, 2), "heard": text, "echo": echo,
            "caught": barge is not None,
            "stop_ms": stop["ms"] if stop else None,
            "from_first_sound_ms": round((stop["t"] - a) * 1000) if stop else None,
            "decision": f"{decision['verdict']} ({decision['reason']}): {decision.get('text', '')!r}" if decision else None,
        })
    user = [o for o in over if not o["echo"]]
    self_pauses = [e for e in starts_ev if id(e) not in used
                   and not any(a - 0.6 <= e["t"] <= b + 0.6 for a, b in speech)]
    resumes = [d for d in decisions if d["verdict"] == "resume"]
    stops = [o["stop_ms"] for o in user if o["stop_ms"] is not None]
    firsts = [o["from_first_sound_ms"] for o in user if o["from_first_sound_ms"] is not None]
    talked = sum(b - a for a, b in playing)
    report = {
        "minutes": round(len(audio) / SR / 60, 1), "nexa_talked_s": round(talked), "turns": len(turns),
        "spoke_over_nexa": len(user), "caught": sum(o["caught"] for o in user),
        "missed": [o for o in user if not o["caught"]],
        "stop_ms_p50": round(float(np.median(stops))) if stops else None, "stop_ms_max": max(stops) if stops else None,
        "from_first_sound_p50": round(float(np.median(firsts))) if firsts else None,
        "from_first_sound_max": max(firsts) if firsts else None,
        "interrupts": sum(1 for d in decisions if d["verdict"] == "interrupt"),
        "resumed": [f"{d['reason']}: {d.get('text', '')!r}" for d in resumes],
        "self_interruptions": [{"at_s": round(e["t"] - starts[0], 1)} for e in self_pauses],
        "echo_segments": sum(o["echo"] for o in over),
        "events": over,
    }
    (folder / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=0.0, help="stop by itself after this long")
    args = parser.parse_args()
    from app.engine import EngineError, build_engine

    print("Starting Nexa for the live barge-in test...")
    try:
        engine = build_engine(progress=lambda step, status, detail: status == "active" and print(f"  loading {step}..."),
                              log=print, on_ignored=lambda text, why: None)
    except EngineError as error:
        raise SystemExit(str(error)) from None
    source = engine.frontend.source
    canceller = getattr(source, "canceller", None)
    if canceller is None or not engine.orchestrator.bargein:
        raise SystemExit("Barge-in is off (no echo cancellation): check VOICEAI_BARGEIN / VOICEAI_AEC and livekit.")
    rec = Recorder()
    raw_read = source.source.read

    def read(timeout=None):
        arrived, block = raw_read(timeout=timeout)
        rec.raw.append((arrived, np.array(block, dtype=np.float32, copy=True)))
        return arrived, block

    source.source.read = read
    process = canceller.process

    def cleaned(block):
        out = process(block)
        rec.clean.append(out.copy())
        return out

    canceller.process = cleaned
    feed = engine.player.on_played

    def played(block, rate):
        rec.played.append((time.perf_counter(), block.copy(), rate))
        if feed is not None:
            feed(block, rate)

    engine.player.on_played = played
    mic = engine.mic.device.label if engine.mic.is_open else "no microphone yet"
    speaker = engine.player.device.label if engine.player.is_open else "no speaker yet"
    print(f"\nReady. Mic: {mic} | Speaker: {speaker}\nTalk to Nexa. Press Ctrl+C when you're done.\n")

    async def run() -> None:
        task = asyncio.create_task(engine.orchestrator.run())
        if args.seconds:
            await asyncio.sleep(args.seconds)
            engine.orchestrator._stop.set()
        await task

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass
    finally:
        print("\nStopping and analysing...")
        orchestrator = engine.orchestrator
        run_id = engine.latency.run_id
        engine.close()
        folder = Path("logs/live") / time.strftime("%Y%m%d-%H%M%S")
        folder.mkdir(parents=True, exist_ok=True)
        audio, _ = rec.timeline()
        save_wav(folder / "mic_raw.wav", audio)
        if rec.clean:
            save_wav(folder / "mic_aec.wav", np.concatenate(rec.clean))
        if rec.played:
            rate = rec.played[0][2]
            save_wav(folder / "speaker.wav", np.concatenate([b for _, b, _ in rec.played]), rate)
        time.sleep(0.5)  # let the latency log writer finish
        events = []
        for line in Path(engine.settings.latency_log).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("run") == run_id:
                events.append(row)
        stt = getattr(engine.frontend.stt, "final_engine", None)
        report = analyse(rec, events, orchestrator.turns, stt, folder)
        report["barge_stats"] = orchestrator.barge_stats.summary()
        report["mic"], report["speaker"] = mic, speaker
        report["aec_delay_ms"] = canceller.delay_ms
        report["half_duplex_mic"] = canceller.half_duplex  # the headset muted its mic while Nexa spoke
        from voice.bandwidth import measure

        report["bandwidth"] = measure(audio, engine.settings).as_dict()  # narrowband (8 kHz) mic?
        (folder / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(f"Spoke over Nexa {report['spoke_over_nexa']}x, caught {report['caught']}, "
              f"missed {len(report['missed'])}, self-interruptions {len(report['self_interruptions'])}.")
        print(f"Report: {folder / 'report.json'}")
        canceller.apm = None  # release LiveKit's handle now, not during interpreter shutdown
        import gc

        gc.collect()


if __name__ == "__main__":
    main()
