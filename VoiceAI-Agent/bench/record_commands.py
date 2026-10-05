"""Record your own voice commands for the WER test and the STT bake-off (plan A1).

Usage: python -m bench.record_commands [--label NAME] [--questions iak] [--start 12]

For each sentence: press Enter, then say it. The take is cut by the live agent's own front-end
(pipeline/orchestrator.py AudioFrontEnd): the same pre-roll (settings.pre_roll_ms), VAD,
Smart Turn, join window and entity waits, so the start of speech is never lost and a pause in a
long sentence doesn't end it. What the live agent heard is shown, so you can redo a take
(r + Enter). A level meter (dBFS) shows the mic is hearing you.

The mic's bandwidth is measured on every take (voice/bandwidth.py) and saved in the manifest;
a phone-call quality (8 kHz) mic gets one plain warning.

Files: bench/data/commands/<label>/NN.wav + manifest.jsonl (reference text, mic, bandwidth,
timings). The sentences come from data: bench/data/record_prompts.txt (edit freely), plus the
quality-set questions of --questions categories. The folder is git-ignored (your voice).
"""

from __future__ import annotations

import argparse
import json
import queue
import time
import wave
from pathlib import Path

import numpy as np

from config.settings import load_settings
from voice.audio_io import MicStream
from voice.bandwidth import NARROWBAND_WARNING, measure
from voice.vad import SAMPLE_RATE, SileroVAD


def save_wav(path: Path, audio: np.ndarray) -> None:
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(SAMPLE_RATE)
        file.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())


def load_prompts(path: Path, categories: list[str]) -> list[str]:
    prompts = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
               if line.strip() and not line.lstrip().startswith("#")]
    quality = Path("bench/data/quality/questions.jsonl")
    if categories and quality.exists():
        for line in quality.read_text(encoding="utf-8").splitlines():
            record = json.loads(line) if line.strip() else {}
            if record.get("category") in categories:
                prompts.append(record["question"])
    return prompts


class Tap:
    """The mic as the front-end's source; keeps the level (dBFS RMS) for the meter."""

    def __init__(self, mic: MicStream) -> None:
        self.mic = mic
        self.level_db = -120.0

    def read(self, timeout: float | None = None):
        arrived, block = self.mic.read(timeout=timeout)
        if block is not None and block.size:
            db = 20 * float(np.log10(np.sqrt(np.mean(block ** 2)) + 1e-9))
            self.level_db = max(db, self.level_db - 1.5)  # fast up, ~75 dB/s down
        return arrived, block

    def drain(self) -> None:
        self.mic.drain()


class Takes:
    """Receives every committed turn from the front-end (its listen-log interface)."""

    enabled = True

    def __init__(self) -> None:
        self.queue: queue.Queue = queue.Queue()

    def save(self, audio, text, **info) -> None:
        self.queue.put((time.perf_counter(), np.array(audio, dtype=np.float32), text, info))


def meter(level_db: float, floor_db: float = -60.0, width: int = 30) -> str:
    """dBFS on a -60..0 scale: speech at -15 dBFS fills three quarters of the bar."""
    filled = round(width * min(1.0, max(0.0, (level_db - floor_db) / -floor_db)))
    return "#" * filled + " " * (width - filled)


def build_frontend(settings, tap: Tap, takes: Takes):
    from pipeline.orchestrator import AudioFrontEnd
    from voice.stt import streaming_from_settings

    turn_detector = None
    if settings.smart_turn:
        from voice.turn_detector import SmartTurn

        turn_detector = SmartTurn(settings.models_dir / "smart_turn" / "smart-turn-v3.2-cpu.onnx",
                                  threshold=settings.smart_turn_threshold)
    vad = SileroVAD(threshold=settings.vad_threshold, start_ms=settings.vad_start_ms, end_ms=settings.vad_end_ms)
    return AudioFrontEnd(tap, vad, streaming_from_settings(settings), emit=lambda event: None,
                         pre_roll_ms=settings.pre_roll_ms, join_window_ms=settings.join_window_ms,
                         min_speech_ms=settings.min_speech_ms, turn_detector=turn_detector,
                         max_wait_ms=settings.smart_turn_max_wait_ms, entity_wait_ms=settings.entity_wait_ms,
                         entity_max_ms=settings.entity_max_ms, bargein=True, listen_log=takes)


def wait_for_take(frontend, tap: Tap, takes: Takes, since: float, timeout_s: float):
    """The first turn committed after `since`, with a live meter; None after timeout_s of nothing."""
    deadline = time.perf_counter() + timeout_s
    while True:
        try:
            at, audio, text, info = takes.queue.get(timeout=0.1)
            if at >= since:
                print()
                return audio, text, info
            continue  # said before Enter: not this take
        except queue.Empty:
            pass
        talking = frontend.stt.active
        if talking:
            deadline = max(deadline, time.perf_counter() + 2)
        if time.perf_counter() > deadline:
            print()
            return None
        state = "recording" if talking else f"listening, speak now ({max(0, deadline - time.perf_counter()):.0f} s)"
        print(f"\r   {state:<32} {tap.level_db:6.1f} dBFS |{meter(tap.level_db)}|", end="", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", default="", help="folder name (default: the microphone's name, e.g. ronin-rap)")
    parser.add_argument("--start", type=int, default=1, help="sentence number to start at")
    parser.add_argument("--prompts", default="bench/data/record_prompts.txt", help="sentences to read, one per line")
    parser.add_argument("--questions", nargs="*", default=[], help="also read these quality-set categories (e.g. iak)")
    parser.add_argument("--timeout", type=float, default=10.0, help="seconds to wait for you to start")
    args = parser.parse_args()
    prompts = load_prompts(Path(args.prompts), args.questions)
    settings = load_settings()

    print("Loading the live agent's listening pipeline (VAD, speech recognition, Smart Turn)...")
    mic = MicStream(device=settings.mic_device)
    mic.start()
    if not args.label:  # the folder is named after the mic: "Headset (RONiN RAP)" -> "ronin-rap"
        name = mic.device.name.splitlines()[0]
        inner = name[name.find("(") + 1 : name.rfind(")")] if "(" in name else name
        args.label = "-".join(inner.lower().replace("-", " ").split()) or "mic"
    folder = Path("bench/data/commands") / args.label
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.jsonl"
    tap, takes = Tap(mic), Takes()
    frontend = build_frontend(settings, tap, takes)
    frontend.start()
    if mic.warning:
        print(f"\n{mic.warning}")
    print(f"\nMic: {mic.device.name.splitlines()[0]} ({mic.device.host_api}). Saving to {folder}\n"
          "Speak normally, as you would talk to the agent. Ctrl+C stops (continue later with --start).\n")
    warned = False
    try:
        index = args.start
        while index <= len(prompts):
            text = prompts[index - 1]
            input(f"[{index:2d}/{len(prompts)}] {text}\n   Press Enter, then say it.")
            result = wait_for_take(frontend, tap, takes, time.perf_counter(), args.timeout)
            if result is None:
                print(f"   Nothing heard in {args.timeout:.0f} s (watch the level bar). Try again.")
                continue
            audio, heard, info = result
            band = measure(audio, settings)
            print(f"   Heard: {heard!r}")
            if band.narrowband and not warned:
                warned = True
                print(f"\n   {NARROWBAND_WARNING}\n")
            if input("   Enter = keep, r + Enter = redo: ").strip().lower() == "r":
                continue
            path = folder / f"{index:02d}.wav"
            save_wav(path, audio)
            record = {"file": path.name, "text": text, "label": args.label, "mic": mic.device.name.splitlines()[0],
                      "host_api": mic.device.host_api, "seconds": round(len(audio) / SAMPLE_RATE, 2),
                      "speech_end_sample": int(info.get("speech_end_sample", len(audio))),
                      "heard_live": heard, "end_of_turn": info.get("why", ""), "bandwidth": band.as_dict()}
            with manifest.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record) + "\n")
            index += 1
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        frontend.stop()
        mic.close()
    print(f"\nSaved in {folder}. Next:  python -m bench.stt_bakeoff {args.label}")


if __name__ == "__main__":
    main()
