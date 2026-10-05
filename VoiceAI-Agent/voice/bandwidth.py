"""How much of the voice's spectrum does the mic really deliver? (narrowband detection)

Bluetooth headsets in hands-free mode often send 8 kHz "phone call" audio, even when Windows
opens the stream at 16 kHz: nothing above ~4 kHz reaches us, consonants (s, f, t, th) are lost
and speech recognition guesses. Measured on AirPods Pro, 2026-10-05: 0.000% of the speech energy
above 4 kHz in every take; a wideband mic has a few %.

`high_band_share` = energy above `cutoff_hz` / total energy, over the frames loud enough to be
speech (`min_level_db`). Narrowband = share below `narrowband_share`. All three come from
settings (bandwidth_*). `BandwidthMonitor` collects live audio until `measure_s` of loud frames
were seen, then decides once.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FRAME = 512  # 32 ms at 16 kHz


def _loud_frames(audio: np.ndarray, min_level_db: float) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    count = len(audio) // FRAME
    if count == 0:
        return np.zeros((0, FRAME), dtype=np.float32)
    frames = audio[: count * FRAME].reshape(count, FRAME)
    level = 20 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-9)
    return frames[level >= min_level_db]


def high_band_share(audio: np.ndarray, sample_rate: int = 16_000, cutoff_hz: float = 4000.0,
                    min_level_db: float = -45.0) -> tuple[float | None, int]:
    """(share of the loud frames' energy above cutoff_hz, number of loud frames). None if no
    frame was loud enough to say anything."""
    frames = _loud_frames(audio, min_level_db)
    if len(frames) == 0:
        return None, 0
    spectrum = np.abs(np.fft.rfft(frames * np.hanning(FRAME), axis=1)) ** 2
    freqs = np.fft.rfftfreq(FRAME, 1 / sample_rate)
    total = float(spectrum[:, freqs > 80].sum())  # below 80 Hz: hum, not voice
    high = float(spectrum[:, freqs >= cutoff_hz].sum())
    return (high / total if total > 0 else 0.0), len(frames)


@dataclass(frozen=True)
class Bandwidth:
    high_share: float | None  # None = not enough loud audio yet
    narrowband: bool
    cutoff_hz: float
    loud_s: float

    def as_dict(self) -> dict:
        return {"high_share": None if self.high_share is None else round(self.high_share, 5),
                "narrowband": self.narrowband, "cutoff_hz": self.cutoff_hz, "loud_s": round(self.loud_s, 2)}


def measure(audio: np.ndarray, settings, sample_rate: int = 16_000) -> Bandwidth:
    share, frames = high_band_share(audio, sample_rate, settings.bandwidth_cutoff_hz, settings.bandwidth_min_level_db)
    narrow = share is not None and share < settings.bandwidth_narrowband_share
    return Bandwidth(share, narrow, settings.bandwidth_cutoff_hz, frames * FRAME / sample_rate)


class BandwidthMonitor:
    """Feed live 16 kHz blocks; after `measure_s` of loud audio `result` is set once."""

    def __init__(self, settings, on_result=None, sample_rate: int = 16_000) -> None:
        self.settings = settings
        self.sample_rate = sample_rate
        self.on_result = on_result
        self.result: Bandwidth | None = None
        self._loud: list[np.ndarray] = []
        self._loud_samples = 0
        self._pending = np.zeros(0, dtype=np.float32)  # live blocks (20 ms) -> whole 32 ms frames

    def reset(self) -> None:
        """A new mic: measure again."""
        self.result, self._loud, self._loud_samples = None, [], 0
        self._pending = np.zeros(0, dtype=np.float32)

    def feed(self, block: np.ndarray) -> None:
        if self.result is not None or block is None:
            return
        self._pending = np.concatenate([self._pending, np.asarray(block, dtype=np.float32).reshape(-1)])
        whole = len(self._pending) // FRAME * FRAME
        if not whole:
            return
        chunk, self._pending = self._pending[:whole], self._pending[whole:]
        frames = _loud_frames(chunk, self.settings.bandwidth_min_level_db)
        if len(frames):
            self._loud.append(frames.reshape(-1))
            self._loud_samples += frames.size
        if self._loud_samples >= self.settings.bandwidth_measure_s * self.sample_rate:
            self.result = measure(np.concatenate(self._loud), self.settings, self.sample_rate)
            self._loud = []
            if self.on_result is not None:
                self.on_result(self.result)


NARROWBAND_WARNING = ("This mic sends phone-call quality audio (8 kHz). Accuracy will be low. "
                      "Use a wired/USB mic for best results.")
