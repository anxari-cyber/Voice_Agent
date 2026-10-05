"""Narrowband (phone-call 8 kHz) mic detection, the recorder's meter, bake-off safety rules."""

from types import SimpleNamespace

import numpy as np

from bench.record_commands import meter
from bench.stt_bakeoff import apply_refusal, is_real
from voice.bandwidth import BandwidthMonitor, high_band_share, measure

SETTINGS = SimpleNamespace(bandwidth_cutoff_hz=4000.0, bandwidth_narrowband_share=0.001,
                           bandwidth_min_level_db=-45.0, bandwidth_measure_s=1.0)


def voice_like(seconds: float, top_hz: float, seed: int = 0) -> np.ndarray:
    """Noise shaped like speech energy, band-limited to `top_hz`, at about -20 dBFS."""
    rng = np.random.default_rng(seed)
    n = int(16_000 * seconds)
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, 1 / 16_000)
    spectrum[(freqs < 100) | (freqs > top_hz)] = 0
    spectrum /= np.maximum(freqs, 100) ** 0.5  # more energy low, like a voice
    audio = np.fft.irfft(spectrum, n)
    return (audio / np.sqrt(np.mean(audio ** 2)) * 0.1).astype(np.float32)


def test_phone_call_audio_is_narrowband_and_a_normal_mic_is_not() -> None:
    narrow = measure(voice_like(2, 3800), SETTINGS)
    wide = measure(voice_like(2, 7800), SETTINGS)
    assert narrow.narrowband and narrow.high_share < 0.001
    assert not wide.narrowband and wide.high_share > 0.01
    assert measure(np.zeros(32_000, np.float32), SETTINGS).high_share is None  # silence: no verdict
    assert high_band_share(np.zeros(100, np.float32))[1] == 0


def test_live_monitor_decides_once_after_enough_speech() -> None:
    results = []
    monitor = BandwidthMonitor(SETTINGS, on_result=results.append)
    audio = voice_like(3, 3800, seed=1)
    for k in range(0, len(audio), 320):
        monitor.feed(audio[k : k + 320])
    assert len(results) == 1 and results[0].narrowband
    monitor.reset()
    assert monitor.result is None


def test_meter_is_in_db_so_normal_speech_fills_the_bar() -> None:
    assert meter(-15).count("#") >= 22  # the bug: -15 dBFS speech showed an empty bar
    assert meter(-60).count("#") == 0 and meter(0).count("#") == 30


def test_bakeoff_refuses_apply_without_a_real_comparison() -> None:
    assert is_real({"mic": "Headset (AirPods Pro)", "host_api": "Windows WASAPI"})
    assert not is_real({"mic": "Kokoro TTS (af_heart)", "host_api": "none"})
    assert not is_real({"text": "entity set without a mic"})
    best = {"name": "a"}
    real = {"real": True, "band": "wideband"}
    narrow = {"real": True, "band": "narrowband"}
    assert "synthetic" in apply_refusal([real, {"real": False, "band": "wideband"}], [best, best], best, 1)
    assert "wideband" in apply_refusal([narrow] * 13, [best, best], best, 10)  # AirPods-only: refused
    assert "only 1" in apply_refusal([real], [best], best, 1)
    assert apply_refusal([real], [best, best], None, 1)
    assert apply_refusal([real] * 10, [best, best], best, 10) == ""
