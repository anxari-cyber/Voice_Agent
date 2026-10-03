"""Echo cancellation for the local mic + speaker (plan 1b step 3): WebRTC APM (AEC3).

Lives in the local audio layer, not the core pipeline: `EchoCancelledSource` wraps the mic
source and hands the pipeline clean 16 kHz blocks; the player reports the exact audio the sound
card took (`Player.on_played`, the reverse stream). A browser client does AEC itself (Phase D).

- 10 ms frames at 16 kHz (APM requirement). The reverse audio is queued by the sound card
  thread and fed to the APM in the capture thread, right before each capture frame, so the APM
  is only ever called from one thread and the reverse frame always comes first.
- Stream delay: measured, not guessed. While Nexa speaks, the raw mic audio is cross-correlated
  (GCC-PHAT) with the reverse stream every ~2 s; the median of the last estimates is passed to
  `set_stream_delay_ms` (laptop speakers ~40-80 ms, Bluetooth 150-300 ms). Until the first
  estimate the hint is the PortAudio-reported output + input latency.
- Warm-up: AEC3 needs a few seconds of far-end audio to converge. `warmed_up` is False until
  `warmup_s` of Nexa's voice went through it (and a delay was measured); barge-in is stricter
  meanwhile (see pipeline/bargein.py).
Measured offline (2026-10-03, simulated laptop echo, 30 s): VAD false starts 13 -> 0, the
user's voice kept at ~0.9, 0.06 ms per frame.
"""

from __future__ import annotations

import threading
from collections import deque

import numpy as np

from voice.resample import StatefulResampler

SAMPLE_RATE = 16_000
FRAME = SAMPLE_RATE // 100  # 10 ms
ACTIVE_RMS = 0.003  # far-end louder than this counts as "Nexa is speaking"
LOUD_RMS = 0.03  # ... and this loud, its residual echo could fool the VAD


def gcc_phat_lag(reference: np.ndarray, captured: np.ndarray, max_lag: int) -> tuple[int, float]:
    """Lag (samples) by which `captured` trails `reference`, and the peak strength
    (peak / mean of the PHAT correlation; > ~8 is a clear echo path)."""
    n = 1 << int(np.ceil(np.log2(len(reference) + len(captured))))
    spectrum = np.fft.rfft(captured, n) * np.conj(np.fft.rfft(reference, n))
    spectrum /= np.abs(spectrum) + 1e-9
    corr = np.fft.irfft(spectrum, n)
    window = corr[: max_lag + 1]  # captured trails the reference: positive lags only
    lag = int(np.argmax(window))
    strength = float(window[lag] / (np.mean(np.abs(corr)) + 1e-12))
    return lag, strength


class EchoCanceller:
    def __init__(self, delay_hint_ms: float = 60.0, noise_suppression: bool = True,
                 warmup_s: float = 2.0, max_delay_ms: int = 500, apm=None,
                 half_duplex_db: float = -75.0, half_duplex_after_s: float = 3.0,
                 on_half_duplex=None) -> None:
        if apm is None:
            from livekit.rtc import AudioProcessingModule

            apm = AudioProcessingModule(echo_cancellation=True, noise_suppression=noise_suppression,
                                        high_pass_filter=True)
        self.apm = apm
        self.warmup_s = warmup_s
        self.max_lag = SAMPLE_RATE * max_delay_ms // 1000
        self._lock = threading.Lock()
        self._incoming: deque[tuple[int, np.ndarray]] = deque(maxlen=200)  # (rate, block) from the sound card
        self._resampler: StatefulResampler | None = None
        self._resampler_rate = 0
        self._reverse = np.zeros(0, dtype=np.float32)  # resampled, not yet fed
        self._capture = np.zeros(0, dtype=np.float32)  # not yet a whole frame
        history = SAMPLE_RATE * 2 + self.max_lag
        self._ref_hist: deque[np.ndarray] = deque(maxlen=history // FRAME)
        self._cap_hist: deque[np.ndarray] = deque(maxlen=SAMPLE_RATE * 2 // FRAME)
        self._estimates: deque[int] = deque(maxlen=5)
        self._since_estimate = 0
        self.delay_ms = int(delay_hint_ms)
        self.measured = False
        self.far_active_s = 0.0
        # Half-duplex check: some Bluetooth headsets mute their mic while they play audio. The raw
        # mic level while Nexa plays vs while it is silent tells (settings: half_duplex_*).
        self.half_duplex_db = half_duplex_db
        self.half_duplex_frames = int(half_duplex_after_s * 100)
        self.on_half_duplex = on_half_duplex
        self.half_duplex = False
        self._level_playing: deque[float] = deque(maxlen=max(self.half_duplex_frames, 1))
        self._level_quiet: deque[float] = deque(maxlen=max(self.half_duplex_frames, 1))
        self._far_now = False
        self.apm.set_stream_delay_ms(self.delay_ms)

    # -- sound card thread ------------------------------------------------------------------------
    def feed_reverse(self, block: np.ndarray, rate: int) -> None:
        """The exact audio the sound card just took (any rate). Cheap: only queues a copy."""
        self._incoming.append((rate, np.array(block, dtype=np.float32, copy=True).reshape(-1)))

    # -- capture thread ---------------------------------------------------------------------------
    @property
    def echo_loud(self) -> bool:
        """Is Nexa's voice that is reaching the mic right now loud? (the reverse audio of the
        last delay + 150 ms). Residual echo can only fool the VAD then."""
        frames = list(self._ref_hist)[-(self.delay_ms + 150) // 10:]
        return any(float(np.sqrt(np.mean(f ** 2))) > LOUD_RMS for f in frames)

    @property
    def warmed_up(self) -> bool:
        return self.far_active_s >= self.warmup_s and self.measured

    def reset(self) -> None:
        """The mic or speaker changed: the echo path is new, measure and converge again."""
        with self._lock:
            self._incoming.clear()
            self._reverse = np.zeros(0, dtype=np.float32)
            self._capture = np.zeros(0, dtype=np.float32)
            self._ref_hist.clear()
            self._cap_hist.clear()
            self._estimates.clear()
            self._level_playing.clear()
            self._level_quiet.clear()
            self.half_duplex = False
            self.measured = False
            self.far_active_s = 0.0

    def process(self, block: np.ndarray) -> np.ndarray:
        """Echo-cancel one mic block (16 kHz float32, any length). Returns the same length
        (the first call may return a few zeros while a 10 ms frame fills up)."""
        with self._lock:
            self._pull_reverse()
            self._capture = np.concatenate([self._capture, np.asarray(block, dtype=np.float32).reshape(-1)])
            out = []
            while len(self._capture) >= FRAME:
                frame, self._capture = self._capture[:FRAME], self._capture[FRAME:]
                self._feed_reverse_frame()
                out.append(self._process_frame(frame))
                self._cap_hist.append(frame)
                self._check_half_duplex(frame)
            self._since_estimate += len(out)
            if self._since_estimate >= 200:  # every ~2 s
                self._since_estimate = 0
                self._estimate_delay()
        cleaned = np.concatenate(out) if out else np.zeros(0, dtype=np.float32)
        size = len(np.asarray(block).reshape(-1))
        if len(cleaned) < size:  # keep the block size the pipeline expects
            cleaned = np.concatenate([np.zeros(size - len(cleaned), dtype=np.float32), cleaned])
        return cleaned[-size:] if len(cleaned) > size else cleaned

    def _pull_reverse(self) -> None:
        while self._incoming:
            rate, block = self._incoming.popleft()
            if rate != SAMPLE_RATE:
                if self._resampler is None or self._resampler_rate != rate:
                    self._resampler, self._resampler_rate = StatefulResampler(rate, SAMPLE_RATE), rate
                block = self._resampler.process(block)
            self._reverse = np.concatenate([self._reverse, block])
        if len(self._reverse) > SAMPLE_RATE:  # capture stalled: keep the newest second
            self._reverse = self._reverse[-SAMPLE_RATE:]

    def _feed_reverse_frame(self) -> None:
        """Feed all the reverse audio that has played by now (keeps both streams in step)."""
        from livekit.rtc import AudioFrame

        while len(self._reverse) >= FRAME:
            frame, self._reverse = self._reverse[:FRAME], self._reverse[FRAME:]
            self._ref_hist.append(frame)
            self._far_now = bool(np.sqrt(np.mean(frame ** 2)) > ACTIVE_RMS)
            if self._far_now:
                self.far_active_s += FRAME / SAMPLE_RATE
            self.apm.process_reverse_stream(AudioFrame(_to_pcm(frame), SAMPLE_RATE, 1, FRAME))

    def _check_half_duplex(self, frame: np.ndarray) -> None:
        if self.half_duplex or not self.half_duplex_frames:
            return
        level = 20 * float(np.log10(np.sqrt(np.mean(frame ** 2)) + 1e-9))
        (self._level_playing if self._far_now else self._level_quiet).append(level)
        playing, quiet = self._level_playing, self._level_quiet
        if len(playing) < playing.maxlen or len(quiet) < quiet.maxlen // 2:
            return
        # muted while playing, alive otherwise (the quiet level is the room / your voice)
        if np.median(playing) < self.half_duplex_db and np.median(quiet) > self.half_duplex_db:
            self.half_duplex = True
            if self.on_half_duplex is not None:
                self.on_half_duplex()

    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        from livekit.rtc import AudioFrame

        audio = AudioFrame(_to_pcm(frame), SAMPLE_RATE, 1, FRAME)
        self.apm.process_stream(audio)
        return np.frombuffer(bytes(audio.data), dtype=np.int16).astype(np.float32) / 32768

    def _estimate_delay(self) -> None:
        if len(self._cap_hist) < self._cap_hist.maxlen or len(self._ref_hist) < self._ref_hist.maxlen:
            return
        captured = np.concatenate(self._cap_hist)
        reference = np.concatenate(self._ref_hist)
        if np.sqrt(np.mean(reference ** 2)) < ACTIVE_RMS or np.sqrt(np.mean(captured ** 2)) < 1e-4:
            return  # Nexa silent or the mic dead: nothing to measure
        # The newest capture sample lines up with the newest reverse sample in processing time,
        # so the lag of the echo inside this window is the delay the APM asks for.
        # Padded in front, the capture trails the reference by exactly the delay.
        reference = reference[-(len(captured) + self.max_lag):]
        padded = np.concatenate([np.zeros(self.max_lag, dtype=np.float32), captured])
        lag, strength = gcc_phat_lag(reference, padded, self.max_lag)
        if strength < 8:
            return
        self._estimates.append(lag)
        delay = round(float(np.median(self._estimates)) * 1000 / SAMPLE_RATE)
        if delay != self.delay_ms or not self.measured:
            self.delay_ms = delay
            self.apm.set_stream_delay_ms(delay)
        self.measured = True


def _to_pcm(frame: np.ndarray) -> bytes:
    return (np.clip(frame, -1.0, 1.0) * 32767).astype(np.int16).tobytes()


class EchoCancelledSource:
    """A mic source (anything with `read(timeout)`) whose blocks come out echo-cancelled."""

    def __init__(self, source, canceller: EchoCanceller) -> None:
        self.source = source
        self.canceller = canceller

    def read(self, timeout: float | None = None):
        arrived, block = self.source.read(timeout=timeout)
        return arrived, self.canceller.process(block)

    def drain(self) -> None:
        drain = getattr(self.source, "drain", None)
        if drain:
            drain()

    def __getattr__(self, name: str):
        return getattr(self.source, name)
