"""Startup check for the desktop app: is everything connected before Nexa starts answering?

1. Phone mic (only with settings.phone_mic): the AndroidMic PC app is started if it isn't
   running, then Nexa waits until the phone really streams. The virtual cable carries exact
   digital silence until the phone connects; the phone's own background noise (about -52 dBFS,
   measured 2026-12-15) is far above `PHONE_LEVEL`.
2. Earbuds: Bluetooth headphones in stereo mode (not their hands-free/call endpoint) become the
   Windows default speaker if they aren't (installing VB-CABLE makes the cable the default),
   and Nexa says a short line in them once the speaker switched. Without phone_mic, no earbuds
   is fine: the current speaker is used.
3. "Say something" runs in the app (app/desktop.py): it needs the conversation loop.

Every wait can be skipped from the window (Skip). Progress is reported like the loading steps:
progress(step, "active" | "done" | "error", detail).
"""

from __future__ import annotations

import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

from voice.audio_devices import same_device
from voice.windows_audio import (
    Endpoint,
    default_device_name,
    endpoints,
    is_virtual,
    set_default_device,
    wired_mic,
)

CHECK_STEPS = (
    ("phone", "Phone microphone"),
    ("earbuds", "Earbuds"),
    ("voice", "Say something"),
    ("myvoice", "Your voice (only you)"),  # Voice ID enrolment, app/desktop.py
)
PHONE_LEVEL = 1e-4  # mic peak (0-1) above this = the phone streams (-80 dBFS; silence is 0.0)
EARBUDS_LINE = "Your earbuds are connected. Now say something, to test the microphone."


# -- the AndroidMic PC app -------------------------------------------------------------------------

def lan_ip() -> str | None:
    """This PC's address on the network the default route uses (Wi-Fi / Ethernet), not a virtual
    adapter (VirtualBox's 192.168.56.1 was picked by AndroidMic's own guess). No packet is sent."""
    import socket

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("10.255.255.255", 1))
            ip = probe.getsockname()[0]
    except OSError:
        return None
    return None if ip.startswith(("127.", "0.")) else ip


def set_config_ip(config: Path, ip: str) -> bool:
    """Write `ip = "<ip>"` into the AndroidMic PC app's settings (TOML). False if there are none."""
    if not config.is_file():
        return False
    lines = [line for line in config.read_text(encoding="utf-8").splitlines()
             if not line.strip().startswith("ip ") and not line.strip().startswith("ip=")]
    config.write_text("\n".join([f'ip = "{ip}"', *lines]) + "\n", encoding="utf-8")
    return True


def socket_state(listening: str | None, connected: bool, current_ip: str | None) -> str:
    """'connected' | 'listening' | 'stuck' from the PC app's sockets.

    Listening on an address this PC no longer has counts as stuck: when Wi-Fi reconnects with a
    new address the app keeps its old socket, and the phone can't reach it (seen 2026-12-16:
    listening on 10.0.11.62 while Wi-Fi had 10.0.11.52).
    """
    if connected:
        return "connected"
    if not listening:
        return "stuck"
    ip = listening.rsplit(":", 1)[0]
    if current_ip and ip not in ("0.0.0.0", current_ip):
        return "stuck"
    return "listening"


class PhoneMicApp:
    """The AndroidMic PC app: receives the phone's audio over Wi-Fi and plays it into VB-CABLE.

    It listens for the phone once; after the phone disconnects it stops listening (seen
    2026-12-15: "device disconnected", no listening socket, every reconnect failed). `ensure()`
    starts it when it isn't running and restarts it when it is stuck like that.
    """

    def __init__(self, path: Path, config: Path | None = None, grace_s: float = 6.0,
                 clock: Callable[[], float] = time.monotonic, ip_fn: Callable[[], str | None] = lan_ip) -> None:
        import os

        self.path = Path(path)
        self.config = config or Path(os.environ.get("APPDATA", "")) / "teamclouday" / "AndroidMic" / "config" / "AndroidMic.toml"
        self.grace_s = grace_s  # a fresh start needs a moment before it listens
        self.clock, self.ip_fn = clock, ip_fn
        self._started = -1e9

    def process(self):
        import psutil

        wanted = str(self.path).lower()
        for process in psutil.process_iter(["exe"]):
            if (process.info.get("exe") or "").lower() == wanted:
                return process
        return None

    def _sockets(self, process) -> tuple[str | None, bool]:
        """(the 'ip:port' it listens on, whether a phone is connected)."""
        import psutil

        listening, connected = None, False
        try:
            for connection in process.net_connections(kind="inet4"):
                if connection.status == psutil.CONN_LISTEN and connection.laddr:
                    listening = f"{connection.laddr.ip}:{connection.laddr.port}"
                elif connection.status == psutil.CONN_ESTABLISHED:
                    connected = True
        except (psutil.Error, OSError):
            pass
        return listening, connected

    def state(self) -> str:
        """'missing' | 'stopped' | 'listening' | 'connected' | 'stuck' (running, not listening
        where the phone can reach it)."""
        process = self.process()
        if process is None:
            return "stopped" if self.path.is_file() else "missing"
        listening, connected = self._sockets(process)
        return socket_state(listening, connected, self.ip_fn())

    def address(self) -> str | None:
        process = self.process()
        return self._sockets(process)[0] if process is not None else None

    def start(self) -> None:
        ip = self.ip_fn()
        if ip:  # listen on the current Wi-Fi address (it can change from day to day)
            set_config_ip(self.config, ip)
        flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        subprocess.Popen([str(self.path)], cwd=str(self.path.parent), creationflags=flags, close_fds=True)
        self._started = self.clock()

    def stop(self) -> None:
        import psutil

        process = self.process()
        if process is not None:
            try:
                process.terminate()
                process.wait(timeout=3)
            except psutil.Error:
                pass

    def ensure(self) -> str:
        """Start or restart it if needed. Returns the state before: see state()."""
        state = self.state()
        if state == "stopped":
            self.start()
        elif state == "stuck" and self.clock() - self._started > self.grace_s:
            self.stop()
            self.start()
        return state


class PhoneMicWatchdog:
    """While Nexa runs: restart the PC app when the phone dropped off (every `every_s`)."""

    def __init__(self, app: PhoneMicApp, log: Callable[[str], None], every_s: float = 5.0) -> None:
        self.app, self.log, self.every_s = app, log, every_s
        self._stop = threading.Event()
        self._last = ""

    def check_once(self) -> None:
        state = self.app.ensure()
        if state != self._last:
            if self._last == "connected" and state != "connected":
                self.log("[audio] Your phone disconnected. In AndroidMic on the phone, tap Connect again.")
            elif state == "connected" and self._last:
                self.log("[audio] Phone microphone connected.")
            self._last = state

    def start(self) -> None:
        def run() -> None:
            while not self._stop.wait(self.every_s):
                try:
                    self.check_once()
                except Exception as error:  # noqa: BLE001 - never let this end the agent
                    self.log(f"[audio] phone mic check failed: {error}")

        threading.Thread(target=run, name="phone-mic-watchdog", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()


# -- the earbuds -----------------------------------------------------------------------------------

def bluetooth_headphones(known: list[Endpoint], bluetooth: list[str], handsfree: list[str]) -> list[Endpoint]:
    """Active Bluetooth speakers in stereo mode (A2DP), not their hands-free (call) endpoints."""
    return [e for e in known if e.direction == "output" and e.enumerator in bluetooth
            and e.enumerator not in handsfree]


def pick_earbuds(known: list[Endpoint], default_output: str | None, bluetooth: list[str],
                 handsfree: list[str]) -> Endpoint | None:
    """The earbuds to use: the Windows default if it already is a pair, else the first one."""
    found = bluetooth_headphones(known, bluetooth, handsfree)
    return next((e for e in found if e.name == default_output), found[0] if found else None)


def pick_speaker(known: list[Endpoint], bluetooth: list[str], handsfree: list[str]) -> Endpoint | None:
    """The speaker to fall back to: earbuds, else wired headphones, else speakers, else any real
    output (a monitor's HDMI audio). Never the virtual cable or a hands-free (call) endpoint."""
    earbuds = bluetooth_headphones(known, bluetooth, handsfree)
    if earbuds:
        return earbuds[0]
    real = [e for e in known if e.direction == "output" and not is_virtual(e) and e.enumerator not in bluetooth]

    def rank(e: Endpoint) -> tuple[bool, bool]:
        name = e.name.lower()
        return ("headphone" not in name and "headset" not in name, "speaker" not in name)

    return min(real, key=rank) if real else None


def headset_speaker(known: list[Endpoint], mic: Endpoint, bluetooth: list[str]) -> Endpoint | None:
    """The headphones that go with a wired headset mic: an output of the same physical device
    (sound card), headphones before speakers; else the best wired output."""
    real = [e for e in known if e.direction == "output" and not is_virtual(e) and e.enumerator not in bluetooth]
    if not real:
        return None

    def rank(e: Endpoint) -> tuple[bool, bool, bool]:
        name = e.name.lower()
        return (e.physical != mic.physical, "headphone" not in name and "headset" not in name, "speaker" not in name)

    return min(real, key=rank)


class SpeakerWatchdog:
    """While Nexa runs (phone mic): earbuds that connect become the speaker; when they
    disconnect, or Windows falls back to the virtual cable (silent: nobody hears Nexa), the best
    real speaker is used (wired headphones first). A wired headset mic that is plugged in brings
    its headphones with it (the audio manager moves the mic); unplugged, the earbuds are back. The audio manager follows the Windows default
    within 2 s, so no restart is needed. A speaker you pick yourself is left alone, unless it is
    the cable."""

    def __init__(self, log: Callable[[str], None], bluetooth: list[str], handsfree: list[str],
                 every_s: float = 2.0, *, endpoints_fn: Callable[[], list[Endpoint]] = endpoints,
                 default_fn: Callable[[str], str | None] = default_device_name,
                 set_default: Callable[[str], bool] = set_default_device) -> None:
        self.log, self.bluetooth, self.handsfree, self.every_s = log, list(bluetooth), list(handsfree), every_s
        self.endpoints_fn, self.default_fn, self.set_default = endpoints_fn, default_fn, set_default
        self._seen: set[str] | None = None  # earbuds connected at the last check (None: first check)
        self._headset: str | None = None  # wired headset mic at the last check
        self._stop = threading.Event()

    def _switch(self, target: Endpoint, default: str | None, why: str) -> None:
        if target.name != default and self.set_default(target.id):
            self.log(f"[audio] {why}: switching the speaker to {target.name}")

    def check_once(self) -> None:
        known = self.endpoints_fn()
        if not known:
            return  # Windows didn't answer: try again next time
        default = self.default_fn("output")
        earbuds = bluetooth_headphones(known, self.bluetooth, self.handsfree)
        ids = {e.id for e in earbuds}
        first, seen, self._seen = self._seen is None, self._seen or set(), ids
        mic = wired_mic(known, self.bluetooth)
        had_headset, self._headset = self._headset, mic.name if mic else None
        if mic is not None and mic.name != had_headset:  # headset plugged in: its headphones
            target = headset_speaker(known, mic, self.bluetooth)
            if target is not None:
                self._switch(target, default, "Headset plugged in")
            return
        if mic is None and had_headset and earbuds:  # headset unplugged: back to the earbuds
            self._switch(earbuds[0], default, "Headset unplugged")
            return
        new = [e for e in earbuds if e.id not in seen]
        if new and not first:
            self._switch(new[0], default, "Earbuds connected")
            return
        current = next((e for e in known if e.direction == "output" and e.name == default), None)
        if (seen - ids and not first) or current is None or is_virtual(current):
            target = pick_speaker(known, self.bluetooth, self.handsfree)
            if target is not None:
                self._switch(target, default, "Earbuds disconnected" if seen - ids else "No speaker you can hear")

    def start(self) -> None:
        def run() -> None:
            while not self._stop.wait(self.every_s):
                try:
                    self.check_once()
                except Exception as error:  # noqa: BLE001 - never let this end the agent
                    self.log(f"[audio] speaker check failed: {error}")

        threading.Thread(target=run, name="speaker-watchdog", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()


# -- the check -------------------------------------------------------------------------------------

class StartupCheck:
    """Phone mic + earbuds steps (blocking: run in a worker thread). See the module docstring."""

    def __init__(self, settings, mic, player, tts, progress: Callable[[str, str, str], None],
                 skip: threading.Event, *, endpoints_fn: Callable[[], list[Endpoint]] = endpoints,
                 default_fn: Callable[[str], str | None] = default_device_name,
                 set_default: Callable[[str], bool] = set_default_device,
                 app: PhoneMicApp | None = None, poll_s: float = 0.25, app_every_s: float = 3.0,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> None:
        self.settings = settings
        self.mic, self.player, self.tts = mic, player, tts
        self.progress = progress
        self.skip = skip
        self.endpoints_fn, self.default_fn, self.set_default = endpoints_fn, default_fn, set_default
        self.app = app or PhoneMicApp(Path(settings.phone_mic_app))
        self.poll_s, self.app_every_s = poll_s, app_every_s
        self.sleep, self.clock = sleep, clock
        self._shown: dict[str, tuple[str, str]] = {}

    def _show(self, step: str, status: str, detail: str) -> None:
        if self._shown.get(step) != (status, detail):  # publish changes only, not every poll
            self._shown[step] = (status, detail)
            self.progress(step, status, detail)

    def _skipped(self, step: str) -> bool:
        if self.skip.is_set():
            self._show(step, "done", "skipped")
            return True
        return False

    def run(self) -> None:
        self.phone()
        self.earbuds()

    # -- 1. phone mic ----------------------------------------------------------------------------
    def _headset(self) -> Endpoint | None:
        """The wired headset mic Nexa uses instead of the phone (headset_mic_first), or None."""
        if not (self.settings.phone_mic and getattr(self.settings, "headset_mic_first", False)):
            return None
        return wired_mic(self.endpoints_fn(), self.settings.bluetooth_enumerators)

    def phone(self) -> bool:
        if not self.settings.phone_mic:
            self._show("phone", "done", "not used (phone_mic is off)")
            return True
        headset = self._headset()
        if headset is not None:
            self._show("phone", "done", f"not needed: using your headset mic ({headset.name})")
            return True
        self._show("phone", "active", "starting the AndroidMic PC app")
        if self.app.ensure() == "missing":
            self._show("phone", "error", f"AndroidMic PC app not found: {self.settings.phone_mic_app}")
            return False
        last_app = self.clock()
        while not self._skipped("phone"):
            if self.mic.is_open and self.mic.level > PHONE_LEVEL:
                self._show("phone", "done", "your phone is streaming")
                return True
            if not self.mic.is_open:
                self._show("phone", "active", f"'{self.settings.phone_mic_device}' (VB-CABLE) not found. "
                                              "Is VB-CABLE installed?")
            else:
                if self.clock() - last_app >= self.app_every_s:  # closed or stuck: (re)start it
                    self.app.ensure()
                    last_app = self.clock()
                address = self.app.address()
                where = f" to {address}" if address else ""
                self._show("phone", "active", f"Open AndroidMic on your phone and tap Connect{where}")
            self.sleep(self.poll_s)
        return False

    # -- 2. earbuds ------------------------------------------------------------------------------
    def earbuds(self) -> bool:
        settings = self.settings
        headset = self._headset()
        if headset is not None:  # the headset's own headphones, not the earbuds
            known = self.endpoints_fn()
            target = headset_speaker(known, headset, settings.bluetooth_enumerators)
            if target is not None and self.default_fn("output") != target.name:
                self.set_default(target.id)
            self._show("earbuds", "done", f"headset: {target.name if target else headset.name}")
            return True
        tried: set[str] = set()
        while not self._skipped("earbuds"):
            default = self.default_fn("output")
            target = pick_earbuds(self.endpoints_fn(), default, settings.bluetooth_enumerators,
                                  settings.bluetooth_handsfree_enumerators)
            if target is None:
                if settings.phone_mic and getattr(settings, "follow_earbuds", False):
                    # no earbuds: wired headphones / speakers now, earbuds once they connect
                    fallback = pick_speaker(self.endpoints_fn(), settings.bluetooth_enumerators,
                                            settings.bluetooth_handsfree_enumerators)
                    if fallback is not None:
                        if default != fallback.name:
                            current = next((e for e in self.endpoints_fn()
                                            if e.direction == "output" and e.name == default), None)
                            if current is None or is_virtual(current):
                                self.set_default(fallback.id)
                                default = fallback.name
                        self._show("earbuds", "done", f"no earbuds, using {default} "
                                                      "(earbuds are used as soon as you connect them)")
                        return True
                if not settings.phone_mic:  # earbuds are optional: use whatever speaker works
                    speaker = self.player.device.label if self.player.is_open and self.player.device else "none"
                    self._show("earbuds", "done", f"no earbuds, using {speaker}")
                    return True
                self._show("earbuds", "active", "Connect your Bluetooth earbuds (take them out of the case)")
            elif default != target.name:
                if target.id not in tried:
                    tried.add(target.id)
                    ok = self.set_default(target.id)
                    self._show("earbuds", "active", f"switching the speaker to {target.name}" if ok else
                               f"Make '{target.name}' the default speaker (Windows Sound settings)")
            elif self.player.is_open and self.player.device and same_device(self.player.device, target.name):
                self._show("earbuds", "active", f"playing a test line in {target.name}")
                self.say(EARBUDS_LINE)
                self._show("earbuds", "done", target.name)
                return True
            else:
                self._show("earbuds", "active", f"switching the speaker to {target.name}")
            self.sleep(self.poll_s)
        return False

    def say(self, text: str) -> None:
        try:
            audio = self.tts.synthesize(text)
        except Exception:  # noqa: BLE001 - a missing test line must not block the start
            return
        self.player.play(audio)
        self.player.wait_until_done()
