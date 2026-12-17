"""Ask Windows which audio devices are the current defaults (IMMDeviceEnumerator via pycaw).

PortAudio only learns the device list when it initialises, so it can't tell that a headset was
just connected. Windows can: this returns the friendly names of the current default mic and
speaker ("Headset (AirPods Pro)", "Headphones (AirPods Pro)"), which voice/audio_devices.py
matches against PortAudio's entries. Returns None when it can't find out (not Windows, no
device, COM error); the agent then falls back to PortAudio's own defaults.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

_initialised = threading.local()


def _com_ready() -> bool:
    if getattr(_initialised, "ok", False):
        return True
    try:
        import comtypes

        comtypes.CoInitialize()  # once per thread
        _initialised.ok = True
    except Exception:  # noqa: BLE001 - not on Windows / no comtypes: no Windows defaults
        _initialised.ok = False
    return _initialised.ok


def default_device_name(direction: str) -> str | None:
    """Friendly name of the Windows default ('console' role) input or output device."""
    if not _com_ready():
        return None
    try:
        from pycaw.constants import EDataFlow, ERole
        from pycaw.utils import AudioUtilities

        flow = EDataFlow.eCapture.value if direction == "input" else EDataFlow.eRender.value
        endpoint = AudioUtilities.GetDeviceEnumerator().GetDefaultAudioEndpoint(flow, ERole.eConsole.value)
        return AudioUtilities.CreateDevice(endpoint).FriendlyName
    except Exception:  # noqa: BLE001 - no default device (e.g. nothing connected) or COM error
        return None


def default_device_names() -> dict[str, str | None]:
    return {"input": default_device_name("input"), "output": default_device_name("output")}


# Windows property keys (API identifiers, as pycaw names them): the driver that created the
# endpoint ("BTHHFENUM", "BTHENUM", "HDAUDIO", "USB"), the physical device's name (shared by the
# mic and speaker endpoints of one headset), and the container id (one id per physical device).
PKEY_ENUMERATOR = "{A45C254E-DF1C-4EFD-8020-67D146A850E0} 24"
PKEY_PHYSICAL_NAME = "{026E516E-B814-414B-83CD-856D6FEF4822} 2"
PKEY_CONTAINER = "{8C7ED206-3F8A-4827-B3AB-AE9E1FAEFC6C} 2"


@dataclass(frozen=True)
class Endpoint:
    name: str  # friendly name, as PortAudio's WASAPI entries are named
    direction: str  # "input" | "output"
    enumerator: str  # driver that created it
    physical: str  # container id, else the physical device's name: same for a headset's mic + speaker
    id: str = ""  # Windows endpoint id ("{0.0.0.00000000}.{guid}"), for set_default_device


def is_virtual(endpoint: Endpoint) -> bool:
    """A virtual device (VB-CABLE: driver ROOT), not something you can hear or talk into."""
    name = endpoint.name.lower()
    return endpoint.enumerator.upper() == "ROOT" or "vb-audio" in name or "virtual" in name


def wired_mic(known: list[Endpoint], bluetooth: list[str]) -> Endpoint | None:
    """A plugged-in headset / USB microphone: an active input that is neither Bluetooth nor
    virtual (the PC's mic socket only shows up while something is plugged into it)."""
    return next((e for e in known if e.direction == "input" and e.enumerator not in bluetooth
                 and not is_virtual(e)), None)


def endpoints() -> list[Endpoint]:
    """Active Windows audio endpoints with their driver and physical device. [] if unknown."""
    if not _com_ready():
        return []
    try:
        import warnings

        from pycaw.utils import AudioUtilities

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # pycaw warns for every property it can't read
            found = []
            for device in AudioUtilities.GetAllDevices():
                if not str(device.state).endswith("Active") or not device.FriendlyName:
                    continue
                props = device.properties
                direction = "input" if device.id.startswith("{0.0.1.") else "output"
                physical = props.get(PKEY_CONTAINER) or props.get(PKEY_PHYSICAL_NAME) or device.FriendlyName
                found.append(Endpoint(device.FriendlyName, direction, str(props.get(PKEY_ENUMERATOR) or ""),
                                      str(physical), device.id))
            return found
    except Exception:  # noqa: BLE001 - COM error: behave as if nothing is known
        return []


def set_default_device(endpoint_id: str) -> bool:
    """Make an endpoint the Windows default for every role (console, multimedia, communications),
    as the Sound settings page does. False if Windows refused or this isn't Windows."""
    if not endpoint_id or not _com_ready():
        return False
    try:
        from pycaw.constants import ERole
        from pycaw.utils import AudioUtilities

        AudioUtilities.SetDefaultDevice(endpoint_id, roles=[ERole.eConsole, ERole.eMultimedia,
                                                            ERole.eCommunications])
        return True
    except Exception:  # noqa: BLE001 - COM error / unknown id: the caller says what to do by hand
        return False
