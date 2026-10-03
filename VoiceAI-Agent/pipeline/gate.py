"""Audio gate for speculative answers (plan step B2).

The answer is prepared while the user may still continue: TTS audio goes into the gate and is
held. On commit, `release()` sends everything held to the player at once and lets later audio
through. On reopen, `discard()` drops it. Audio can never reach the speaker before `release()`.
"""

from __future__ import annotations

import threading

import numpy as np


class AudioGate:
    def __init__(self, sink) -> None:
        self.sink = sink
        self._lock = threading.Lock()
        self._held: list[tuple[np.ndarray, bool]] = []  # (chunk, protected)
        self.released = False
        self.discarded = False
        self.decided = threading.Event()  # set by release() or discard()

    def play(self, audio: np.ndarray, protected: bool = False) -> None:
        with self._lock:
            if self.discarded:
                return
            if not self.released:
                self._held.append((audio, protected))
                return
        _play(self.sink, audio, protected)

    def release(self) -> None:
        with self._lock:
            if self.released or self.discarded:
                return
            self.released = True
            held, self._held = self._held, []
            for chunk, protected in held:  # under the lock: later chunks can't overtake the held ones
                _play(self.sink, chunk, protected)
        self.decided.set()

    def discard(self) -> None:
        with self._lock:
            if self.released:
                return
            self.discarded = True
            self._held = []
        self.decided.set()

    @property
    def held_samples(self) -> int:
        with self._lock:
            return sum(len(c) for c, _ in self._held)


class GateSwitch:
    """The TTS worker's fixed sink: forwards to the current turn's gate."""

    def __init__(self) -> None:
        self.gate: AudioGate | None = None

    def play(self, audio: np.ndarray, protected: bool = False) -> None:
        gate = self.gate
        if gate is not None:
            gate.play(audio, protected)


def _play(sink, audio: np.ndarray, protected: bool) -> None:
    """Pass the protected flag only when set: simple sinks only take `play(audio)`."""
    if protected:
        sink.play(audio, protected=True)
    else:
        sink.play(audio)
