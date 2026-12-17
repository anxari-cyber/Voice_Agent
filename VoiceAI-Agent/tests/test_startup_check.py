"""Startup check (app/startup_check.py) with fake devices: no phone, earbuds or sound card needed."""

import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from app.startup_check import (
    EARBUDS_LINE,
    PhoneMicApp,
    PhoneMicWatchdog,
    SpeakerWatchdog,
    StartupCheck,
    bluetooth_headphones,
    pick_earbuds,
    pick_speaker,
    set_config_ip,
    socket_state,
)
from voice.audio_devices import AudioDevice
from voice.windows_audio import Endpoint

BT, HF = ["BTHENUM", "BTHHFENUM", "BTHLEDEVICE", "BTHLE"], ["BTHHFENUM"]
GRAVITY = Endpoint("Headphones (Gravity)", "output", "BTHENUM", "gravity", "{0.0.0.00000000}.{gravity}")
GRAVITY_CALL = Endpoint("Headset (Gravity)", "output", "BTHHFENUM", "gravity", "{0.0.0.00000000}.{call}")
CABLE_IN = Endpoint("CABLE Input (VB-Audio Virtual Cable)", "output", "ROOT", "cable", "{0.0.0.00000000}.{cable}")
MONITOR = Endpoint("LCD (NVIDIA High Definition Audio)", "output", "HDAUDIO", "nvidia", "{0.0.0.00000000}.{nv}")


def settings(phone_mic: bool = True):
    return SimpleNamespace(phone_mic=phone_mic, phone_mic_app=Path("C:/AndroidMic/android-mic.exe"),
                           phone_mic_device="CABLE Output", bluetooth_enumerators=BT,
                           bluetooth_handsfree_enumerators=HF)


class FakeMic:
    def __init__(self, level_after: int | None = 0, is_open: bool = True) -> None:
        self.is_open, self.polls, self.level_after = is_open, 0, level_after

    @property
    def level(self) -> float:  # silent until the phone "connects" after `level_after` polls
        self.polls += 1
        return 0.003 if self.level_after is not None and self.polls > self.level_after else 0.0


class FakePlayer:
    def __init__(self, device_name: str | None = None) -> None:
        self.device = AudioDevice(5, device_name, "Windows WASAPI", 0, 2, 48_000.0) if device_name else None
        self.is_open = device_name is not None
        self.played: list[int] = []

    def play(self, audio) -> None:
        self.played.append(len(audio))

    def wait_until_done(self) -> None:
        pass


class FakeTTS:
    def __init__(self) -> None:
        self.said: list[str] = []

    def synthesize(self, text: str):
        self.said.append(text)
        return np.zeros(2400, dtype=np.float32)


class World:
    """Windows' endpoints and default speaker; setting the default moves the player there."""

    def __init__(self, known, default, player: FakePlayer, follow: bool = True) -> None:
        self.known, self.default, self.player, self.follow = list(known), default, player, follow
        self.set_calls: list[str] = []

    def set_default(self, endpoint_id: str) -> bool:
        self.set_calls.append(endpoint_id)
        self.default = next(e.name for e in self.known if e.id == endpoint_id)
        if self.follow:  # the device manager reopens the speaker on the new default
            self.player.__init__(self.default)
        return True


class FakeApp:
    def __init__(self, state: str = "listening", address: str | None = "192.168.1.50:54345") -> None:
        self.state, self._address, self.ensured = state, address, 0

    def ensure(self) -> str:
        self.ensured += 1
        return self.state

    def address(self) -> str | None:
        return self._address


def check(mic, player, world: World, cfg=None, app_state: str = "listening", skip=None, address="192.168.1.50:54345"):
    steps: list[tuple[str, str, str]] = []
    tts = FakeTTS()
    apps = FakeApp(app_state, address)

    sleeps = {"n": 0}

    def sleep(_s):
        sleeps["n"] += 1
        assert sleeps["n"] < 200, "the check never finished"

    c = StartupCheck(cfg or settings(), mic, player, tts, lambda *s: steps.append(s), skip or threading.Event(),
                     endpoints_fn=lambda: world.known, default_fn=lambda d: world.default,
                     set_default=world.set_default, app=apps, poll_s=0, sleep=sleep)
    return c, steps, tts, apps


# ---- picking the earbuds ---------------------------------------------------------------------

def test_only_stereo_bluetooth_speakers_count_as_earbuds() -> None:
    assert bluetooth_headphones([GRAVITY, GRAVITY_CALL, CABLE_IN, MONITOR], BT, HF) == [GRAVITY]


def test_the_default_earbuds_win_else_the_first_pair() -> None:
    other = Endpoint("Headphones (P47)", "output", "BTHENUM", "p47", "{p47}")
    assert pick_earbuds([GRAVITY, other], "Headphones (P47)", BT, HF) == other
    assert pick_earbuds([GRAVITY, other], "CABLE Input (VB-Audio Virtual Cable)", BT, HF) == GRAVITY
    assert pick_earbuds([CABLE_IN], None, BT, HF) is None


# ---- 1. phone mic ----------------------------------------------------------------------------

def test_phone_step_waits_for_the_phone_and_says_where_to_connect() -> None:
    player = FakePlayer(GRAVITY.name)
    c, steps, _, apps = check(FakeMic(level_after=3), player, World([GRAVITY], GRAVITY.name, player))
    assert c.phone()
    assert ("phone", "active", "Open AndroidMic on your phone and tap Connect to 192.168.1.50:54345") in steps
    assert steps[-1] == ("phone", "done", "your phone is streaming")
    assert apps.ensured  # the PC app was started / checked


def test_phone_step_reports_a_missing_pc_app() -> None:
    player = FakePlayer(GRAVITY.name)
    c, steps, _, _ = check(FakeMic(), player, World([GRAVITY], GRAVITY.name, player), app_state="missing")
    assert not c.phone()
    assert steps[-1][:2] == ("phone", "error")


def test_phone_step_is_skipped_without_phone_mic_and_on_skip() -> None:
    player = FakePlayer(GRAVITY.name)
    c, steps, _, apps = check(FakeMic(), player, World([GRAVITY], GRAVITY.name, player), cfg=settings(False))
    assert c.phone() and steps[-1][1] == "done" and not apps.ensured
    skip = threading.Event()
    skip.set()
    c, steps, _, _ = check(FakeMic(level_after=None), player, World([GRAVITY], GRAVITY.name, player), skip=skip)
    assert not c.phone()
    assert steps[-1] == ("phone", "done", "skipped")


# ---- 2. earbuds ------------------------------------------------------------------------------

def test_earbuds_become_the_default_speaker_when_the_cable_took_it() -> None:
    player = FakePlayer(CABLE_IN.name)
    world = World([GRAVITY, GRAVITY_CALL, CABLE_IN], CABLE_IN.name, player)
    c, steps, tts, _ = check(FakeMic(), player, world)
    assert c.earbuds()
    assert world.set_calls == [GRAVITY.id]  # the stereo endpoint, not the call one
    assert tts.said == [EARBUDS_LINE] and player.played  # the test line played in the earbuds
    assert steps[-1] == ("earbuds", "done", GRAVITY.name)


def test_earbuds_step_waits_until_they_are_connected() -> None:
    player = FakePlayer(MONITOR.name)
    world = World([MONITOR], MONITOR.name, player)
    c, steps, _, _ = check(FakeMic(), player, world)
    polls = []

    def sleep(_s):  # the earbuds come out of the case on the third poll
        polls.append(1)
        if len(polls) == 3:
            world.known.append(GRAVITY)
    c.sleep = sleep
    assert c.earbuds()
    assert ("earbuds", "active", "Connect your Bluetooth earbuds (take them out of the case)") in steps
    assert steps[-1] == ("earbuds", "done", GRAVITY.name)


def test_no_earbuds_is_fine_without_phone_mic() -> None:
    player = FakePlayer(MONITOR.name)
    c, steps, tts, _ = check(FakeMic(), player, World([MONITOR], MONITOR.name, player), cfg=settings(False))
    assert c.earbuds()
    assert steps[-1][:2] == ("earbuds", "done") and "no earbuds" in steps[-1][2]
    assert tts.said == []


def test_earbuds_step_tells_you_when_windows_refuses_the_switch() -> None:
    player = FakePlayer(CABLE_IN.name)
    world = World([GRAVITY, CABLE_IN], CABLE_IN.name, player)
    world.set_default = lambda endpoint_id: False
    skip = threading.Event()
    c, steps, _, _ = check(FakeMic(), player, world, skip=skip)
    c.sleep = lambda s: skip.set()  # one round, then the user presses Skip
    assert not c.earbuds()
    assert ("earbuds", "active", "Make 'Headphones (Gravity)' the default speaker (Windows Sound settings)") in steps


# ---- the AndroidMic PC app -------------------------------------------------------------------

class ScriptedApp(PhoneMicApp):
    """PhoneMicApp with its process and sockets replaced by a script of states."""

    def __init__(self, states: list[str], now: list[float]) -> None:
        super().__init__(Path("C:/AndroidMic/android-mic.exe"), Path("unused.toml"), grace_s=6.0,
                         clock=lambda: now[0], ip_fn=lambda: None)
        self.states, self.actions = list(states), []

    def state(self) -> str:
        return self.states.pop(0) if len(self.states) > 1 else self.states[0]

    def start(self) -> None:
        self.actions.append("start")
        self._started = self.clock()

    def stop(self) -> None:
        self.actions.append("stop")


def test_the_pc_app_is_started_when_not_running_and_restarted_when_stuck() -> None:
    now = [100.0]
    app = ScriptedApp(["stopped", "stuck", "stuck"], now)
    assert app.ensure() == "stopped" and app.actions == ["start"]
    now[0] += 2  # just started: it needs a moment before it listens
    app.ensure()
    assert app.actions == ["start"]
    now[0] += 10  # still not listening (the phone disconnected and it gave up): restart
    app.ensure()
    assert app.actions == ["start", "stop", "start"]


def test_a_listening_or_connected_app_is_left_alone() -> None:
    now = [100.0]
    for state in ("listening", "connected"):
        app = ScriptedApp([state], now)
        app.ensure()
        assert app.actions == []


def test_listening_on_an_old_wifi_address_counts_as_stuck() -> None:
    # Wi-Fi reconnected with a new address: the old socket can't be reached by the phone
    assert socket_state("192.168.1.62:54345", False, "192.168.1.52") == "stuck"
    assert socket_state("192.168.1.52:54345", False, "192.168.1.52") == "listening"
    assert socket_state("0.0.0.0:54345", False, "192.168.1.52") == "listening"
    assert socket_state("192.168.1.62:54345", False, None) == "listening"  # no network: leave it
    assert socket_state(None, False, "192.168.1.52") == "stuck"
    assert socket_state(None, True, "192.168.1.52") == "connected"


def test_config_ip_follows_the_current_wifi_address(tmp_path) -> None:
    config = tmp_path / "AndroidMic.toml"
    config.write_text('ip = "192.168.56.1"\nport = 54345\nauto_connect = true\n', encoding="utf-8")
    assert set_config_ip(config, "192.168.1.50")
    text = config.read_text(encoding="utf-8")
    assert 'ip = "192.168.1.50"' in text and "192.168.56.1" not in text and "port = 54345" in text
    assert not set_config_ip(tmp_path / "missing.toml", "192.168.1.50")


def test_watchdog_says_when_the_phone_drops_off_and_comes_back() -> None:
    now = [100.0]
    app = ScriptedApp(["connected", "stuck", "connected"], now)
    logs: list[str] = []
    dog = PhoneMicWatchdog(app, logs.append)
    for _ in range(3):
        dog.check_once()
    assert "disconnected" in logs[0] and "Connect again" in logs[0]
    assert logs[1] == "[audio] Phone microphone connected."


# ---- earbuds in / out while Nexa runs (SpeakerWatchdog) --------------------------------------

WIRED = Endpoint("Headphones (High Definition Audio Device)", "output", "HDAUDIO", "jack", "{0.0.0.00000000}.{jack}")


def watchdog(world: World):
    notices: list[str] = []
    dog = SpeakerWatchdog(notices.append, BT, HF, endpoints_fn=lambda: world.known,
                          default_fn=lambda d: world.default, set_default=world.set_default)
    return dog, notices


def test_fallback_speaker_is_earbuds_then_wired_headphones_never_the_cable() -> None:
    assert pick_speaker([CABLE_IN, MONITOR, WIRED, GRAVITY, GRAVITY_CALL], BT, HF) == GRAVITY
    assert pick_speaker([CABLE_IN, MONITOR, WIRED, GRAVITY_CALL], BT, HF) == WIRED
    assert pick_speaker([CABLE_IN, MONITOR], BT, HF) == MONITOR
    assert pick_speaker([CABLE_IN], BT, HF) is None


def test_earbuds_that_connect_while_talking_become_the_speaker() -> None:
    player = FakePlayer(WIRED.name)
    world = World([WIRED, CABLE_IN], WIRED.name, player)
    dog, notices = watchdog(world)
    dog.check_once()  # wired headphones, no earbuds: nothing to do
    assert world.set_calls == []
    world.known += [GRAVITY, GRAVITY_CALL]  # Windows keeps the wired headphones as default
    dog.check_once()
    assert world.default == GRAVITY.name and "Earbuds connected" in notices[-1]


def test_earbuds_that_disconnect_hand_over_to_wired_headphones_not_the_cable() -> None:
    player = FakePlayer(GRAVITY.name)
    world = World([GRAVITY, WIRED, MONITOR, CABLE_IN], GRAVITY.name, player)
    dog, notices = watchdog(world)
    dog.check_once()
    world.known.remove(GRAVITY)
    world.default = CABLE_IN.name  # Windows fell back to the virtual cable: silent
    dog.check_once()
    assert world.default == WIRED.name and "Earbuds disconnected" in notices[-1]


def test_earbuds_that_disconnect_prefer_wired_headphones_over_the_monitor() -> None:
    player = FakePlayer(GRAVITY.name)
    world = World([GRAVITY, MONITOR, WIRED], GRAVITY.name, player)
    dog, _ = watchdog(world)
    dog.check_once()
    world.known.remove(GRAVITY)
    world.default = MONITOR.name
    dog.check_once()
    assert world.default == WIRED.name


def test_a_speaker_you_pick_yourself_is_left_alone_unless_it_is_the_cable() -> None:
    player = FakePlayer(GRAVITY.name)
    world = World([GRAVITY, WIRED, CABLE_IN], GRAVITY.name, player)
    dog, _ = watchdog(world)
    dog.check_once()
    world.default = WIRED.name  # you switched to the wired headphones in Windows
    dog.check_once()
    dog.check_once()
    assert world.default == WIRED.name and world.set_calls == []
    world.default = CABLE_IN.name
    dog.check_once()
    assert world.default == GRAVITY.name  # the cable is never a speaker


def test_with_follow_earbuds_no_earbuds_doesnt_block_the_start() -> None:
    cfg = settings()
    cfg.follow_earbuds = True
    player = FakePlayer(CABLE_IN.name)
    world = World([WIRED, CABLE_IN], CABLE_IN.name, player)
    c, steps, _, _ = check(FakeMic(), player, world, cfg=cfg)
    assert c.earbuds()
    assert world.default == WIRED.name  # off the cable
    assert steps[-1][:2] == ("earbuds", "done") and WIRED.name in steps[-1][2]


# ---- a wired headset with a mic: its mic and its headphones ----------------------------------

JACK_MIC = Endpoint("Microphone (High Definition Audio Device)", "input", "HDAUDIO", "hda", "{0.0.1.00000000}.{jackmic}")
WIRED_HDA = Endpoint("Headphones (High Definition Audio Device)", "output", "HDAUDIO", "hda", "{0.0.0.00000000}.{jack2}")


def test_headset_plugged_in_moves_the_speaker_off_the_earbuds_and_back_when_unplugged() -> None:
    player = FakePlayer(GRAVITY.name)
    world = World([GRAVITY, WIRED_HDA, MONITOR, CABLE_IN], GRAVITY.name, player)
    dog, notices = watchdog(world)
    dog.check_once()
    assert world.set_calls == []
    world.known.append(JACK_MIC)  # headset plugged in
    dog.check_once()
    assert world.default == WIRED_HDA.name and "Headset plugged in" in notices[-1]
    dog.check_once()
    assert world.default == WIRED_HDA.name  # stays
    world.known.remove(JACK_MIC)  # unplugged: the earbuds are still there
    dog.check_once()
    assert world.default == GRAVITY.name and "Headset unplugged" in notices[-1]


def test_headset_already_plugged_in_at_start_skips_the_phone_and_earbuds_waits() -> None:
    cfg = settings()
    cfg.follow_earbuds = cfg.headset_mic_first = True
    player = FakePlayer(GRAVITY.name)
    world = World([GRAVITY, WIRED_HDA, CABLE_IN, JACK_MIC], GRAVITY.name, player)
    c, steps, tts, apps = check(FakeMic(level_after=None), player, world, cfg=cfg)
    assert c.phone() and "headset mic" in steps[-1][2] and not apps.ensured
    assert c.earbuds()
    assert world.default == WIRED_HDA.name and steps[-1] == ("earbuds", "done", f"headset: {WIRED_HDA.name}")
    assert tts.said == []
