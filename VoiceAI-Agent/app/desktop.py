"""Nexa desktop app: a native window (pywebview / Edge WebView2) around the local web UI.

    main thread:    the window (pywebview needs the main thread)
    engine thread:  asyncio loop -> UI server (ui/server.py) + engine (app/engine.py)

The window opens immediately with a loading screen; the models load in the background and
report their progress. Closing the window stops everything. Without pywebview, the UI opens in
the default browser instead (`--browser` forces that).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
import webbrowser
from pathlib import Path

from app.engine import STEPS, EngineError, build_engine
from config.settings import PROJECT_DIR
from ui.hub import EventUI, Hub
from ui.server import UIServer

APP_NAME = "Nexa"
SETTINGS_FILE = PROJECT_DIR / "config" / "ui_settings.json"
DEFAULTS = {"speed": 1.0, "silence_ms": 500, "voice": "", "theme": "dark", "save_utterances": False,
            "listen_test": False}
LIMITS = {"speed": (0.7, 1.4), "silence_ms": (400, 1600)}


def load_ui_settings() -> dict:
    try:
        saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    return {**DEFAULTS, **{k: v for k, v in saved.items() if k in DEFAULTS}}


def clean_settings(values: dict, current: dict) -> dict:
    result = dict(current)
    for key, value in values.items():
        if key not in DEFAULTS:
            continue
        if key in LIMITS:
            low, high = LIMITS[key]
            try:
                value = min(high, max(low, float(value)))
            except (TypeError, ValueError):
                continue
            value = int(value) if key == "silence_ms" else round(value, 2)
        elif key == "theme":
            value = "light" if value == "light" else "dark"
        elif key in ("save_utterances", "listen_test"):
            value = value is True or value == "true"
        else:
            value = str(value)
        result[key] = value
    return result


class NexaApp:
    def __init__(self) -> None:
        self.hub = Hub()
        self.ui = EventUI(self.hub)
        self.server = UIServer(self.hub)
        self.engine = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.ready = threading.Event()
        self.settings = load_ui_settings()
        self._stop = threading.Event()
        self.hub.on_command = self.command

    # -- engine thread -----------------------------------------------------------------------------
    def run_engine_thread(self) -> threading.Thread:
        thread = threading.Thread(target=lambda: asyncio.run(self._main()), name="nexa-engine", daemon=True)
        thread.start()
        return thread

    async def _main(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.hub.loop = self.loop
        await self.server.start()
        self.ready.set()
        names = dict(STEPS)
        for step, label in STEPS:
            self.hub.publish({"type": "step", "step": step, "label": label, "status": "waiting", "detail": ""})

        def progress(step: str, status: str, detail: str) -> None:
            self.hub.publish({"type": "step", "step": step, "label": names[step], "status": status, "detail": detail})

        try:
            self.engine = await self.loop.run_in_executor(None, lambda: build_engine(
                ui=self.ui, progress=progress, log=lambda text: self.ui.notice(text.replace("[audio] ", "")),
                on_ignored=self.ui.ignored))
        except (EngineError, Exception) as error:  # noqa: BLE001 - show every startup failure in the window
            self.hub.publish({"type": "phase", "phase": "error", "error": str(error)})
            await self._wait_for_close()
            return
        self._voices = sorted(p.stem for p in (Path(self.engine.settings.models_dir) / "kokoro-torch" / "voices").glob("*.pt"))
        self.apply_settings(self.settings, save=False)
        self.publish_vocabulary()
        self.hub.publish({"type": "phase", "phase": "ready", "startup_s": round(self.engine.startup_s, 1)})
        watcher = asyncio.ensure_future(self._watch())
        try:
            await self.engine.orchestrator.run()
        finally:
            watcher.cancel()
            await self.server.stop()

    async def _wait_for_close(self) -> None:
        while not self._stop.is_set():
            await asyncio.sleep(0.2)
        await self.server.stop()

    async def _watch(self) -> None:
        """Mic level for the orb (~16 per second) and device changes."""
        last_devices, last_level, last_sent = None, -1.0, 0.0
        while True:
            await asyncio.sleep(0.06)
            engine = self.engine
            mic, player = engine.mic, engine.player
            level = round(min(1.0, mic.level * 3.0), 2) if mic.is_open and not engine.frontend.muted else 0.0
            now = time.perf_counter()
            if abs(level - last_level) >= 0.02 or now - last_sent > 1.0:
                self.hub.publish({"type": "level", "mic": level})
                last_level, last_sent = level, now
            devices = (mic.device.label if mic.is_open and mic.device else "",
                       player.device.label if player.is_open and player.device else "")
            if devices != last_devices:
                self.hub.publish({"type": "devices", "mic": devices[0], "speaker": devices[1]})
                last_devices = devices

    # -- commands from the UI (asyncio thread) -----------------------------------------------------
    def command(self, message: dict) -> None:
        engine = self.engine
        cmd = message.get("cmd")
        if engine is None:
            return
        orchestrator = engine.orchestrator
        if cmd == "interrupt":
            orchestrator.interrupt()
        elif cmd == "mute":
            muted = bool(message.get("muted"))
            orchestrator.set_muted(muted)
            self.hub.publish({"type": "muted", "muted": muted})
        elif cmd == "new_chat":
            orchestrator.new_conversation()
            self.hub.publish({"type": "cleared"})
        elif cmd == "settings":
            self.apply_settings(clean_settings(message.get("settings", {}), self.settings))
        elif cmd == "vocabulary":
            lines = [str(line) for line in message.get("terms", []) if isinstance(line, str)]
            vocabulary = getattr(orchestrator, "vocabulary", None)
            if vocabulary is not None:
                vocabulary.set_terms(lines)
                self.publish_vocabulary()

    def apply_settings(self, settings: dict, save: bool = True) -> None:
        engine = self.engine
        engine.tts.config.speed = settings["speed"]
        engine.frontend.join_window = settings["silence_ms"] / 1000
        log = engine.frontend.utterance_log
        if log is not None:
            log.enabled = bool(settings["save_utterances"]) or engine.settings.save_utterances
        listen = bool(settings["listen_test"])  # listen test: only show / save what was heard
        engine.orchestrator.listen_only = listen
        if getattr(engine.frontend, "listen_log", None) is not None:
            engine.frontend.listen_log.enabled = listen
        voice = settings["voice"] or engine.tts.config.voice
        if voice in self._voices and voice != getattr(engine.tts, "_loaded_voice", engine.tts.config.voice):
            path = Path(engine.settings.models_dir) / "kokoro-torch" / "voices" / f"{voice}.pt"
            engine.tts.voice_pack = engine.tts._pipeline.load_voice(str(path)).to(engine.tts.device)
            engine.tts._loaded_voice = voice
        settings = {**settings, "voice": voice}
        self.settings = settings
        self.hub.publish({"type": "settings", "settings": settings, "voices": self._voices,
                          "limits": LIMITS})
        if save:
            try:
                SETTINGS_FILE.write_text(json.dumps(settings, indent=2), encoding="utf-8")
            except OSError:
                pass

    def publish_vocabulary(self) -> None:
        """The effective term list for the Settings window; the model's hint follows it."""
        engine = self.engine
        vocabulary = getattr(engine.orchestrator, "vocabulary", None)
        if vocabulary is None:
            return
        engine.orchestrator.builder.set_extra(vocabulary.prompt_hint(engine.settings.vocabulary_in_prompt))
        self.hub.publish({"type": "vocabulary", "terms": vocabulary.terms, "file": str(vocabulary.path)})

    # -- shutdown ----------------------------------------------------------------------------------
    def shutdown(self) -> None:
        self._stop.set()
        engine = self.engine
        if engine is not None and self.loop is not None and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(engine.orchestrator.stop)
            time.sleep(0.5)
            engine.close()


def main() -> None:
    parser = argparse.ArgumentParser(prog="nexa", description="Nexa desktop app")
    parser.add_argument("--browser", action="store_true", help="open the UI in the browser instead")
    args = parser.parse_args()

    app = NexaApp()
    thread = app.run_engine_thread()
    if not app.ready.wait(15):
        raise SystemExit("The Nexa UI server did not start.")
    icon = PROJECT_DIR / "ui" / "web" / "icon.ico"
    try:
        if args.browser:
            raise ImportError
        import webview
    except ImportError:
        print(f"Nexa is running at {app.server.url}  (Ctrl+C to quit)")
        webbrowser.open(app.server.url)
        try:
            while thread.is_alive():
                thread.join(0.5)
        except KeyboardInterrupt:
            pass
        app.shutdown()
        return
    window = webview.create_window(APP_NAME, app.server.url, width=1180, height=800, min_size=(820, 600),
                                   background_color="#0b0d12")
    window.events.closed += app.shutdown
    webview.start(icon=str(icon) if icon.exists() else None)
    app.shutdown()


if __name__ == "__main__":
    main()
