"""Automatic device selection and hot-plug, with fake device lists (no real audio devices)."""

import queue

import pytest

from voice.audio_devices import (
    AudioDevice,
    AudioDeviceError,
    bluetooth_output_for,
    candidates,
    same_device,
)
from voice.device_manager import AudioManager

MME, DS, WASAPI, WDMKS = "MME", "Windows DirectSound", "Windows WASAPI", "Windows WDM-KS"
HOST_APIS_ORDER = [MME, DS, WASAPI, WDMKS]


def dev(index: int, name: str, api: str, inputs: int = 0, outputs: int = 0, rate: float = 48_000.0) -> AudioDevice:
    return AudioDevice(index, name, api, inputs, outputs, rate)


def host_apis(default_in: dict[str, int] | None = None, default_out: dict[str, int] | None = None) -> list[dict]:
    default_in, default_out = default_in or {}, default_out or {}
    return [{"name": api, "default_input_device": default_in.get(api, -1),
             "default_output_device": default_out.get(api, -1)} for api in HOST_APIS_ORDER]


# ---- ranking ---------------------------------------------------------------------------------

def test_windows_default_first_then_wasapi_mme_directsound() -> None:
    devices = [
        dev(0, "Microphone (USB Audio)", MME, inputs=1),
        dev(1, "Headset (AirPods Pro)", MME, inputs=1),
        dev(2, "Headset (AirPods Pro)", DS, inputs=1),
        dev(3, "Headset (AirPods Pro)", WASAPI, inputs=1, rate=16_000),
        dev(4, "Microphone (USB Audio)", WASAPI, inputs=1),
    ]
    ranked = candidates("input", windows_default="Headset (AirPods Pro)", devices=devices,
                        host_apis=host_apis(default_in={WASAPI: 4}))
    assert [d.index for d in ranked[:3]] == [3, 1, 2]  # the Windows default, WASAPI -> MME -> DS
    assert ranked[3].index == 4  # then PortAudio's default


def test_wdm_ks_is_never_picked_automatically_but_an_override_can() -> None:
    devices = [dev(9, "Headset (@System32\\drivers\\bthhfenum.sys,#2;%1 Hands-Free%0", WDMKS, inputs=1, rate=8_000)]
    apis = host_apis(default_in={WDMKS: 9})
    assert candidates("input", devices=devices, host_apis=apis) == []
    assert [d.index for d in candidates("input", wanted="9", devices=devices, host_apis=apis)] == [9]


def test_mme_truncated_names_still_match_the_windows_default() -> None:
    mme = dev(1, "Headphones (High Definition Aud", MME, outputs=2)
    assert same_device(mme, "Headphones (High Definition Audio Device)")
    assert not same_device(dev(2, "Headphones (High", MME, outputs=2), "Headphones (High Definition Audio Device)")


def ep(name, direction, enumerator, physical):
    from voice.windows_audio import Endpoint

    return Endpoint(name, direction, enumerator, physical)


BT, HF = ["BTHENUM", "BTHHFENUM"], ["BTHHFENUM"]


def test_bluetooth_hands_free_mic_pairs_by_driver_and_physical_device_not_by_name() -> None:
    # names in another language, and a second headset: only driver + physical device count
    mic = dev(3, "Micro-casque (Ohrhörer X)", WASAPI, inputs=1, rate=16_000)
    outputs = [dev(4, "Lautsprecher (Realtek)", WASAPI, outputs=2), dev(5, "Kopfhörer (Ohrhörer X)", WASAPI, outputs=2),
               dev(6, "Freisprech (Ohrhörer X)", WASAPI, outputs=1), dev(7, "Kopfhörer (Andere)", WASAPI, outputs=2)]
    known = [ep("Micro-casque (Ohrhörer X)", "input", "BTHHFENUM", "dev-x"), ep("Lautsprecher (Realtek)", "output", "HDAUDIO", "pc"),
             ep("Kopfhörer (Ohrhörer X)", "output", "BTHENUM", "dev-x"), ep("Freisprech (Ohrhörer X)", "output", "BTHHFENUM", "dev-x"),
             ep("Kopfhörer (Andere)", "output", "BTHENUM", "dev-y")]
    assert bluetooth_output_for(mic, outputs, known, HF).index == 6  # its hands-free output first
    assert bluetooth_output_for(mic, outputs[:2], known, HF).index == 5  # Windows 11 unified endpoint
    usb = dev(8, "Microphone (USB)", WASAPI, inputs=1)
    assert bluetooth_output_for(usb, outputs, known + [ep("Microphone (USB)", "input", "USB", "usb")], HF) is None
    assert bluetooth_output_for(mic, outputs, [], HF) is None  # nothing known: keep the default


def test_with_bluetooth_earbuds_a_non_bluetooth_mic_comes_first() -> None:
    from voice.audio_devices import non_bluetooth_first, output_is_bluetooth

    mics = [dev(1, "Headset (AirPods Pro)", WASAPI, inputs=1, rate=16_000), dev(2, "Microphone (Realtek)", WASAPI, inputs=1)]
    known = [ep("Headset (AirPods Pro)", "input", "BTHHFENUM", "ap"), ep("Microphone (Realtek)", "input", "HDAUDIO", "pc"),
             ep("Headphones (AirPods Pro)", "output", "BTHENUM", "ap")]
    assert output_is_bluetooth("Headphones (AirPods Pro)", known, BT)
    assert not output_is_bluetooth("Speakers (Realtek)", known, BT)
    assert [d.index for d in non_bluetooth_first(mics, known, BT)] == [2, 1]
    assert [d.index for d in non_bluetooth_first(mics, [], BT)] == [1, 2]  # nothing known: unchanged


# ---- manager with fake streams ---------------------------------------------------------------

class FakeWorld:
    """Pretend audio system: a device list that can change, a Windows default, dead devices."""

    def __init__(self, devices: list[AudioDevice], defaults: dict[str, str | None]) -> None:
        self.devices = list(devices)
        self.defaults = dict(defaults)
        self.dead: set[int] = set()  # opens, but no audio ever arrives
        self.broken: set[int] = set()  # fails to open
        self.silent: set[int] = set()  # opens, audio flows, only zeros
        self.unplugged: set[int] = set()  # was working, now its callbacks stopped
        self.reinits = 0

    def reinit(self) -> None:
        self.reinits += 1


class FakeStream:
    def __init__(self, world: FakeWorld) -> None:
        self.world = world
        self.device = None
        self.is_open = False
        self.warning = ""
        self.available = True
        self.opened: list[int] = []

    def open(self, device: AudioDevice) -> None:
        self.close()
        present = {d.index for d in self.world.devices}
        if device.index in self.world.broken or device.index not in present:
            raise AudioDeviceError(f"cannot open {device.label}")
        self.device, self.is_open = device, True
        self.opened.append(device.index)

    def close(self) -> None:
        self.is_open = False

    def probe(self):
        if self.device.index in self.world.dead:
            return False, "no audio arrived within 3 s"
        if self.device.index in self.world.silent:
            return False, "silent (only zeros)"
        return True, "ok"

    def alive(self) -> bool:
        return self.is_open and self.device.index not in self.world.unplugged

    def set_available(self, available: bool) -> None:
        self.available = available

    def read(self, timeout=None):
        return 0.0, None


def manager(world: FakeWorld, **kwargs) -> tuple[AudioManager, FakeStream, FakeStream, list[str]]:
    logs: list[str] = []
    mic, speaker = FakeStream(world), FakeStream(world)
    mgr = AudioManager(mic, speaker, log=logs.append, devices_fn=lambda: list(world.devices),
                       host_apis_fn=lambda: host_apis(), windows_default=lambda d: world.defaults.get(d),
                       reinit=world.reinit, **{"endpoints_fn": list, **kwargs})
    return mgr, mic, speaker, logs


LAPTOP_MIC = [dev(0, "Microphone (Realtek)", MME, inputs=1), dev(1, "Microphone (Realtek)", WASAPI, inputs=1)]
SPEAKERS = [dev(10, "Speakers (Realtek)", WASAPI, outputs=2)]
HEADSET = [dev(20, "Headset (AirPods Pro)", WASAPI, inputs=1, rate=16_000),
           dev(21, "Headset (AirPods Pro)", MME, inputs=1, rate=16_000),
           dev(22, "Headphones (AirPods Pro)", WASAPI, outputs=2)]


def test_only_wdm_ks_devices_means_waiting_not_crashing() -> None:
    world = FakeWorld([dev(9, "Headset (bthhfenum Hands-Free)", WDMKS, inputs=1, rate=8_000), *SPEAKERS],
                      {"input": None, "output": "Speakers (Realtek)"})
    mgr, mic, speaker, logs = manager(world)
    mgr.start(monitor=False)
    assert not mic.is_open and speaker.is_open
    assert any("Microphone disconnected, waiting" in line for line in logs)
    with pytest.raises(queue.Empty):
        mgr.read(timeout=0.01)  # the pipeline just sees "no audio yet"


def test_a_dead_host_api_entry_falls_through_to_the_next_one() -> None:
    world = FakeWorld([*HEADSET, *LAPTOP_MIC, *SPEAKERS],
                      {"input": "Headset (AirPods Pro)", "output": "Speakers (Realtek)"})
    world.dead.add(20)  # WASAPI entry opens but never delivers audio
    mgr, mic, _, logs = manager(world)
    mgr.start(monitor=False)
    assert mic.opened[:2] == [20, 21]  # WASAPI tried first, then the same headset on MME
    assert mic.device.index == 21
    assert any("Microphone using: Headset (AirPods Pro) (MME)" in line for line in logs)
    assert any("skipped Headset (AirPods Pro) (WASAPI): no audio arrived" in line for line in logs)


def test_a_silent_device_is_only_used_when_nothing_else_answers() -> None:
    world = FakeWorld([*LAPTOP_MIC, *SPEAKERS], {"input": "Microphone (Realtek)", "output": "Speakers (Realtek)"})
    world.silent.update({0, 1})
    mgr, mic, _, logs = manager(world)
    mgr.start(monitor=False)
    assert mic.is_open and mic.device.index == 1
    assert any("only sends silence" in line for line in logs)


def test_unplug_then_replug_switches_away_and_back() -> None:
    world = FakeWorld([*HEADSET, *LAPTOP_MIC, *SPEAKERS],
                      {"input": "Headset (AirPods Pro)", "output": "Headphones (AirPods Pro)"})
    mic_changes = []
    mgr, mic, speaker, logs = manager(world, on_mic_change=lambda: mic_changes.append(1))
    mgr.start(monitor=False)
    assert (mic.device.index, speaker.device.index) == (20, 22)
    assert mgr.check_once() is False  # healthy: nothing to do

    # Unplug the headset: its streams stop, it disappears, Windows falls back to the laptop.
    world.unplugged.update({20, 22})
    world.devices = [*LAPTOP_MIC, *SPEAKERS]
    world.defaults = {"input": "Microphone (Realtek)", "output": "Speakers (Realtek)"}
    assert mgr.check_once() is True
    assert (mic.device.index, speaker.device.index) == (1, 10)
    assert world.reinits == 1  # PortAudio re-scanned
    assert any("Microphone switched to: Microphone (Realtek) (WASAPI)" in line for line in logs)

    # Replug: Windows makes the headset the default again -> the agent follows.
    world.unplugged.clear()
    world.devices = [*HEADSET, *LAPTOP_MIC, *SPEAKERS]
    world.defaults = {"input": "Headset (AirPods Pro)", "output": "Headphones (AirPods Pro)"}
    assert mgr.check_once() is True
    assert (mic.device.index, speaker.device.index) == (20, 22)
    assert len(mic_changes) == 3  # startup, unplug, replug: VAD/STT reset each time


def test_no_mic_at_all_then_one_is_connected() -> None:
    world = FakeWorld([*SPEAKERS], {"input": None, "output": "Speakers (Realtek)"})
    mgr, mic, _, logs = manager(world)
    mgr.start(monitor=False)
    assert not mic.is_open
    assert mgr.check_once() is True  # still waiting: re-scans
    assert logs.count("[audio] Microphone disconnected, waiting... (connect one; checking every 2 s)") == 1

    world.devices = [*HEADSET, *SPEAKERS]
    world.defaults["input"] = "Headset (AirPods Pro)"
    mgr.check_once()
    assert mic.is_open and mic.device.index == 20
    assert any("Microphone connected: Headset (AirPods Pro) (WASAPI)" in line for line in logs)


def test_speaker_lost_mid_answer_makes_playback_unavailable_instead_of_hanging() -> None:
    world = FakeWorld([*LAPTOP_MIC, *SPEAKERS], {"input": "Microphone (Realtek)", "output": "Speakers (Realtek)"})
    mgr, _, speaker, logs = manager(world)
    mgr.start(monitor=False)
    world.unplugged.add(10)
    world.devices = [*LAPTOP_MIC]
    world.defaults["output"] = None
    mgr.check_once()
    assert not speaker.is_open and speaker.available is False
    assert any("Speaker disconnected, waiting" in line for line in logs)


def test_a_failed_default_is_not_retried_every_check() -> None:
    world = FakeWorld([*HEADSET, *LAPTOP_MIC, *SPEAKERS],
                      {"input": "Headset (AirPods Pro)", "output": "Speakers (Realtek)"})
    world.dead.update({20, 21})  # the headset is the Windows default but never delivers audio
    mgr, mic, _, _ = manager(world)
    mgr.start(monitor=False)
    assert mic.device.index == 1  # fell back to the laptop mic
    assert mgr.check_once() is False  # no ping-pong: the default did not change since last time


def test_override_is_respected_and_default_changes_are_ignored_for_it() -> None:
    world = FakeWorld([*HEADSET, *LAPTOP_MIC, *SPEAKERS],
                      {"input": "Headset (AirPods Pro)", "output": "Speakers (Realtek)"})
    mgr, mic, _, _ = manager(world, mic_override="Realtek")
    mgr.start(monitor=False)
    assert mic.device.index == 1
    world.defaults["input"] = "Something Else"
    assert mgr.check_once() is False


# ---- phone as mic: only the virtual cable, never another mic -------------------------------

def test_mic_only_override_uses_the_silent_cable_instead_of_the_earbuds_mic() -> None:
    world = FakeWorld([
        dev(1, "CABLE Output (VB-Audio Virtual Cable)", WASAPI, inputs=2),
        dev(2, "Headset (Gravity)", WASAPI, inputs=1, rate=16_000),
        dev(3, "Headphones (Gravity)", WASAPI, outputs=2),
    ], {"input": "Headset (Gravity)", "output": "Headphones (Gravity)"})
    world.silent.add(1)  # the phone isn't streaming yet: the cable sends exact zeros
    mgr, mic, _, logs = manager(world, mic_override="CABLE Output", mic_only_override=True)
    mgr.start(monitor=False)
    assert mic.device.index == 1
    assert 2 not in mic.opened  # the earbuds' mic was never opened (it would start call mode)
    assert not any("only sends silence" in line for line in logs)  # expected for a cable: no alarm


def test_without_mic_only_override_a_silent_override_falls_back_to_a_working_mic() -> None:
    world = FakeWorld([
        dev(1, "CABLE Output (VB-Audio Virtual Cable)", WASAPI, inputs=2),
        dev(2, "Microphone (USB Audio)", WASAPI, inputs=1),
    ], {"input": "Microphone (USB Audio)"})
    world.silent.add(1)
    mgr, mic, _, _ = manager(world, mic_override="CABLE Output")
    mgr.start(monitor=False)
    assert mic.device.index == 2


def test_mic_only_override_keeps_the_silent_wasapi_cable_over_noisy_mme() -> None:
    world = FakeWorld([
        dev(1, "CABLE Output (VB-Audio Virtual Cable)", WASAPI, inputs=2),
        dev(2, "CABLE Output (VB-Audio Virtual ", MME, inputs=2),
    ], {"input": "CABLE Output (VB-Audio Virtual Cable)"})
    world.silent.add(1)  # measured 2026-12-15: WASAPI gives exact zeros, MME adds noise and "works"
    mgr, mic, _, _ = manager(world, mic_override="CABLE Output", mic_only_override=True)
    mgr.start(monitor=False)
    assert mic.device.index == 1


# ---- phone mic + a wired headset: the headset mic while it is plugged in --------------------

CABLE = dev(1, "CABLE Output (VB-Audio Virtual Cable)", WASAPI, inputs=2)
JACK_MIC = dev(30, "Microphone (High Definition Audio Device)", WASAPI, inputs=2)
JACK_OUT = dev(31, "Headphones (High Definition Audio Device)", WASAPI, outputs=2)
EARBUDS_MIC = dev(2, "Headset (Gravity)", WASAPI, inputs=1, rate=16_000)


def headset_world(plugged: bool):
    world = FakeWorld([CABLE, EARBUDS_MIC, JACK_OUT, *([JACK_MIC] if plugged else [])],
                      {"input": "CABLE Output (VB-Audio Virtual Cable)",
                       "output": "Headphones (High Definition Audio Device)"})
    world.known = [ep("CABLE Output (VB-Audio Virtual Cable)", "input", "ROOT", "cable"),
                   ep("Headset (Gravity)", "input", "BTHHFENUM", "gravity"),
                   ep("Headphones (High Definition Audio Device)", "output", "HDAUDIO", "hda")]
    if plugged:
        world.known.append(ep("Microphone (High Definition Audio Device)", "input", "HDAUDIO", "hda"))
    return world


def test_wired_headset_mic_is_used_instead_of_the_phone_and_never_the_earbuds_mic() -> None:
    world = headset_world(plugged=True)
    mgr, mic, _, _ = manager(world, mic_override="CABLE Output", mic_only_override=True, wired_mic_first=True,
                             bluetooth=BT, endpoints_fn=lambda: world.known)
    mgr.start(monitor=False)
    assert mic.device.index == 30
    assert 2 not in mic.opened


def test_headset_mic_plugged_in_and_out_switches_without_a_restart() -> None:
    world = headset_world(plugged=False)
    mgr, mic, _, logs = manager(world, mic_override="CABLE Output", mic_only_override=True, wired_mic_first=True,
                                bluetooth=BT, endpoints_fn=lambda: world.known)
    mgr.start(monitor=False)
    assert mic.device.index == 1  # the phone
    assert mgr.check_once() is False

    plugged = headset_world(plugged=True)  # plug the headset in
    world.devices, world.known = plugged.devices, plugged.known
    assert mgr.check_once() is True
    assert mic.device.index == 30
    assert any("Microphone switched to: Microphone (High Definition Audio Device)" in line for line in logs)
    assert mgr.check_once() is False  # stays put

    unplugged = headset_world(plugged=False)  # and out again: back to the phone
    world.devices, world.known = unplugged.devices, unplugged.known
    world.unplugged.add(30)
    assert mgr.check_once() is True
    assert mic.device.index == 1


def test_windows_not_answering_is_not_an_unplugged_headset() -> None:
    world = headset_world(plugged=True)
    answer = {"known": world.known}
    mgr, mic, _, _ = manager(world, mic_override="CABLE Output", mic_only_override=True, wired_mic_first=True,
                             bluetooth=BT, endpoints_fn=lambda: answer["known"])
    mgr.start(monitor=False)
    answer["known"] = []  # COM error
    assert mgr.check_once() is False
    assert mic.device.index == 30


def test_without_wired_mic_first_the_phone_stays_the_mic() -> None:
    world = headset_world(plugged=True)
    mgr, mic, _, _ = manager(world, mic_override="CABLE Output", mic_only_override=True,
                             bluetooth=BT, endpoints_fn=lambda: world.known)
    mgr.start(monitor=False)
    assert mic.device.index == 1
