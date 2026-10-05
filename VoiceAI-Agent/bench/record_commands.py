"""Record your own voice commands for the WER test (roadmap Step 1.4, amendment #7).

Usage: python -m bench.record_commands --label wired      (or --label airpods, etc.)
       python -m bench.record_commands --label wired --start 12   (continue at command 12)

For each command: press Enter, then say the sentence shown. Recording starts when you speak
and stops 0.7 s after you finish (same VAD + join window as the agent). Parakeet's transcript is
shown straight away, so you can redo a take (type r + Enter) if something went wrong.

Files: bench/data/commands/<label>/NN.wav + manifest.jsonl (reference text, mic, timings).
The sentences come from data, not code: bench/data/record_prompts.txt (edit freely), plus the
questions of the quality set with --questions (e.g. --questions iak: your Idara Al Khair ones).
The folder is git-ignored: these are recordings of your voice.
"""

from __future__ import annotations

import argparse
import json
import queue
import time
import wave
from collections import deque
from pathlib import Path

import numpy as np

from config.settings import load_settings
from voice.audio_io import MicStream
from voice.vad import SAMPLE_RATE, SileroVAD

PRE_ROLL_MS = 500
JOIN_WINDOW_MS = 700
MAX_SECONDS = 15.0


def save_wav(path: Path, audio: np.ndarray) -> None:
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(SAMPLE_RATE)
        file.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())


def record_one(mic: MicStream, vad: SileroVAD) -> tuple[np.ndarray, int] | None:
    """Wait for speech, record until JOIN_WINDOW_MS of silence. Returns (audio, speech_end_sample)."""
    while True:  # drop audio captured while the user was reading the prompt
        try:
            mic.read(timeout=0)
        except queue.Empty:
            break
    vad.reset()
    pre_roll: deque[np.ndarray] = deque(maxlen=PRE_ROLL_MS // 20)
    chunks: list[np.ndarray] = []
    seen = origin = 0
    speech_end = None
    deadline = time.perf_counter() + 10
    shown = 0.0
    loudest = 0.0
    while True:
        try:
            _, block = mic.read(timeout=0.2)
        except queue.Empty:
            continue
        seen += len(block)
        loudest = max(loudest * 0.9, float(np.abs(block).max()) if block.size else 0.0)
        if time.perf_counter() - shown > 0.1:  # live feedback: is the mic hearing you?
            shown = time.perf_counter()
            bar = "#" * min(30, int(loudest * 100))
            state = "recording" if chunks else f"listening, speak now ({max(0, deadline - shown):.0f} s)"
            print(f"\r   {state:<32} level |{bar:<30}|", end="", flush=True)
        events = vad.process(block)
        if chunks:
            chunks.append(block)
        else:
            pre_roll.append(block)
        for event in events:
            if event.kind == "speech_start":
                if not chunks:
                    chunks = list(pre_roll)
                    origin = seen - sum(len(c) for c in chunks)
                speech_end = None  # speech again: the pause was mid-sentence
            elif event.kind == "speech_end" and chunks:
                speech_end = event.sample - origin
        if not chunks and time.perf_counter() > deadline:
            print()
            return None
        if chunks:
            length = sum(len(c) for c in chunks)
            if speech_end is not None and length - speech_end >= SAMPLE_RATE * JOIN_WINDOW_MS // 1000:
                print()
                return np.concatenate(chunks), speech_end
            if length >= SAMPLE_RATE * MAX_SECONDS:
                print()
                return np.concatenate(chunks), length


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="", help="folder name (default: the microphone's name, e.g. ronin-rap)")
    parser.add_argument("--start", type=int, default=1, help="command number to start at")
    parser.add_argument("--no-check", action="store_true", help="don't transcribe each take")
    parser.add_argument("--prompts", default="bench/data/record_prompts.txt", help="sentences to read, one per line")
    parser.add_argument("--questions", nargs="*", default=[], help="also read these quality-set categories (e.g. iak)")
    args = parser.parse_args()
    COMMANDS = load_prompts(Path(args.prompts), args.questions)
    settings = load_settings()

    stt = None
    if not args.no_check:
        from voice.stt import ParakeetSTT

        print("Loading Parakeet to show each transcript...")
        stt = ParakeetSTT(Path(settings.models_dir) / settings.stt_onnx_dir, model=settings.stt_onnx_model,
                          quantization=settings.stt_quantization)
    mic = MicStream(device=settings.mic_device)
    vad = SileroVAD()
    mic.start()
    if not args.label:  # the folder is named after the mic: "Headset (RONiN RAP)" -> "ronin-rap"
        name = mic.device.name.splitlines()[0]
        inner = name[name.find("(") + 1 : name.rfind(")")] if "(" in name else name
        args.label = "-".join(inner.lower().replace("-", " ").split()) or "mic"
    folder = Path("bench/data/commands") / args.label
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.jsonl"
    print(f"\nMic: {mic.device.name} ({mic.device.host_api}). Saving to {folder}\n"
          "Speak normally, as you would talk to the agent. Ctrl+C stops (continue later with --start).\n")
    try:
        index = args.start
        while index <= len(COMMANDS):
            text = COMMANDS[index - 1]
            input(f"[{index:2d}/{len(COMMANDS)}] {text}\n   Press Enter, then say it.")
            result = record_one(mic, vad)
            if result is None:
                print("   No speech heard in 10 s. Try again.")
                continue
            audio, speech_end = result
            if stt is not None:
                print(f"   Heard: {stt.transcribe(audio[:speech_end])!r}")
            if input("   Enter = keep, r + Enter = redo: ").strip().lower() == "r":
                continue
            path = folder / f"{index:02d}.wav"
            save_wav(path, audio)
            record = {"file": path.name, "text": text, "label": args.label, "mic": mic.device.name,
                      "host_api": mic.device.host_api, "seconds": round(len(audio) / SAMPLE_RATE, 2),
                      "speech_end_sample": int(speech_end)}
            with manifest.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record) + "\n")
            index += 1
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        mic.close()
    print(f"\nDone. Now run:  python -m bench.stt_bench {args.label}")


if __name__ == "__main__":
    main()
