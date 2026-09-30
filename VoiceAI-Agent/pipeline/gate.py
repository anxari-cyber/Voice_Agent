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
        self._held: list[np.ndarray] = []
        self.released = False
        self.discarded = False
        self.decided = threading.Event()  # set by release() or discard()

    def play(self, audio: np.ndarray) -> None:
        with self._lock:
            if self.discarded:
                return
            if not self.released:
                self._held.append(audio)
                return
        self.sink.play(audio)

    def release(self) -> None:
        with self._lock:
            if self.released or self.discarded:
                return
            self.released = True
            held, self._held = self._held, []
            for chunk in held:  # under the lock: later chunks can't overtake the held ones
                self.sink.play(chunk)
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
            return sum(len(c) for c in self._held)


class GateSwitch:
    """The TTS worker's fixed sink: forwards to the current turn's gate."""

    def __init__(self) -> None:
        self.gate: AudioGate | None = None

    def play(self, audio: np.ndarray) -> None:
        gate = self.gate
        if gate is not None:
            gate.play(audio)
