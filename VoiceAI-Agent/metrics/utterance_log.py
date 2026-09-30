"""Optional diagnostics: keep the last N things the user said (audio + transcript).

Off by default. When on (Settings -> "Keep my last 20 sentences", or VOICEAI_SAVE_UTTERANCES=true),
each finished turn is saved as logs/utterances/<time>.wav plus a line in index.jsonl with the
transcript and why it was answered or ignored. Only the newest `keep` recordings are kept, so it
never grows. The files stay on this PC (logs/ is git-ignored). Plan step A2 replays them through
the candidate speech recognisers.
"""

from __future__ import annotations

import json
import threading
import time
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000


class UtteranceLog:
    def __init__(self, folder: Path | str, keep: int = 20, enabled: bool = False) -> None:
        self.folder = Path(folder)
        self.keep = keep
        self.enabled = enabled
        self._lock = threading.Lock()
        self._count = 0

    def save(self, audio: np.ndarray, text: str, **info: object) -> Path | None:
        if not self.enabled or audio is None or len(audio) == 0:
            return None
        with self._lock:
            self.folder.mkdir(parents=True, exist_ok=True)
            self._count += 1
            name = time.strftime("%Y%m%d-%H%M%S") + f"-{self._count:04d}.wav"
            path = self.folder / name
            with wave.open(str(path), "wb") as file:
                file.setnchannels(1)
                file.setsampwidth(2)
                file.setframerate(SAMPLE_RATE)
                file.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
            record = {"file": name, "text": text, "seconds": round(len(audio) / SAMPLE_RATE, 2), **info}
            with (self.folder / "index.jsonl").open("a", encoding="utf-8") as index:
                index.write(json.dumps(record, default=str) + "\n")
            self._prune()
            return path

    def _prune(self) -> None:
        files = sorted(self.folder.glob("*.wav"))
        for old in files[: max(0, len(files) - self.keep)]:
            old.unlink(missing_ok=True)
        index = self.folder / "index.jsonl"
        kept = {f.name for f in self.folder.glob("*.wav")}
        lines = [line for line in index.read_text(encoding="utf-8").splitlines()
                 if line.strip() and json.loads(line).get("file") in kept]
        index.write_text("".join(line + "\n" for line in lines), encoding="utf-8")

    def records(self) -> list[dict]:
        index = self.folder / "index.jsonl"
        if not index.exists():
            return []
        return [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines() if line.strip()]
