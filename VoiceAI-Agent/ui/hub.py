"""Bridge between the voice engine and the Nexa UI.

The engine runs in worker threads; the UI talks WebSocket JSON. `Hub.publish()` is thread-safe:
it hands each message to the asyncio loop, which sends it to every connected window. The hub
also keeps a snapshot (state, loading steps, devices, conversation, settings), so a window that
connects late (or reloads) immediately shows the current picture.

`EventUI` is the orchestrator's UI (same methods as the console UI) and turns engine callbacks
into messages. Message types are documented in ui/PROTOCOL.md.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Callable
from typing import Any

from websockets.exceptions import ConnectionClosed

MAX_HISTORY = 200


class Hub:
    def __init__(self) -> None:
        self.loop: asyncio.AbstractEventLoop | None = None
        self._clients: set = set()
        self._lock = threading.Lock()
        self.snapshot: dict[str, Any] = {
            "app": "Nexa",
            "phase": "loading",  # loading | ready | error
            "state": "loading",  # loading | listening | thinking | speaking | muted
            "steps": {},
            "devices": {"mic": "", "speaker": ""},
            "history": [],
            "settings": {},
            "vocabulary": [],
            "muted": False,
            "error": "",
        }
        self.on_command: Callable[[dict], None] = lambda message: None

    # -- engine side (any thread) ----------------------------------------------------------------
    def publish(self, message: dict) -> None:
        message.setdefault("t", time.time())
        self._remember(message)
        loop = self.loop
        if loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(self._broadcast, json.dumps(message))

    def _remember(self, message: dict) -> None:
        kind = message.get("type")
        with self._lock:
            snap = self.snapshot
            if kind == "state":
                snap["state"] = message["state"]
            elif kind == "phase":
                snap["phase"] = message["phase"]
                snap["error"] = message.get("error", "")
            elif kind == "step":
                snap["steps"][message["step"]] = {k: message[k] for k in ("label", "status", "detail")}
            elif kind == "devices":
                snap["devices"] = {"mic": message.get("mic", ""), "speaker": message.get("speaker", "")}
            elif kind == "turn":
                snap["history"].append(message)
                del snap["history"][:-MAX_HISTORY]
            elif kind == "cleared":
                snap["history"] = []
            elif kind == "settings":
                snap["settings"] = {**message["settings"], "voices": message.get("voices", [])}
            elif kind == "muted":
                snap["muted"] = message["muted"]
            elif kind == "vocabulary":
                snap["vocabulary"] = list(message.get("terms", []))
            elif kind == "voice_id":
                snap["voice_id"] = {k: v for k, v in message.items() if k not in ("type", "t")}
            elif kind == "enroll":
                snap["enroll"] = {k: v for k, v in message.items() if k not in ("type", "t")}

    def snapshot_message(self) -> str:
        with self._lock:
            return json.dumps({"type": "snapshot", **json.loads(json.dumps(self.snapshot))})

    # -- asyncio side ----------------------------------------------------------------------------
    def _broadcast(self, text: str) -> None:
        for client in list(self._clients):
            asyncio.ensure_future(self._send(client, text))

    async def _send(self, client, text: str) -> None:
        try:
            await client.send(text)
        except Exception:  # noqa: BLE001 - a closed window must not break the others
            self._clients.discard(client)

    async def serve_client(self, connection) -> None:
        self._clients.add(connection)
        try:
            await connection.send(self.snapshot_message())
            async for raw in connection:
                try:
                    message = json.loads(raw)
                except (TypeError, ValueError):
                    continue
                if isinstance(message, dict):
                    try:
                        self.on_command(message)
                    except Exception as error:  # noqa: BLE001 - a bad command must not drop the window
                        self.publish({"type": "notice", "text": f"Command failed: {error}", "level": "warn"})
        except ConnectionClosed:
            pass
        finally:
            self._clients.discard(connection)


class EventUI:
    """Orchestrator UI that publishes to the hub (replaces the console UI in the app)."""

    def __init__(self, hub: Hub) -> None:
        self.hub = hub
        self._agent: list[str] = []
        # Startup "say something" check: words heard go here (kind "partial" / "final") instead
        # of the conversation, so the test sentence doesn't appear as a turn.
        self.capture: Callable[[str, str], None] | None = None

    def state(self, name: str) -> None:
        self.hub.publish({"type": "state", "state": name})

    def user_partial(self, text: str) -> None:
        if self.capture is not None:
            self.capture("partial", text)
            return
        self.hub.publish({"type": "user_partial", "text": text})

    def user_final(self, text: str) -> None:
        if self.capture is not None:
            self.capture("final", text)
            return
        self.hub.publish({"type": "user_final", "text": text})

    def heard(self, text: str, unsure: list[str]) -> None:
        """Listen test: what speech recognition heard (no answer follows)."""
        if self.capture is not None:
            return  # already reported by user_final
        self.hub.publish({"type": "heard", "text": text, "unsure": unsure})

    def agent_start(self) -> None:
        self._agent = []
        self.hub.publish({"type": "agent_start"})

    def agent_delta(self, text: str) -> None:
        self._agent.append(text)
        self.hub.publish({"type": "agent_delta", "text": text})

    def turn_done(self, stats) -> None:
        stages = {
            "heard": stats.ms("speech_end", "playback_start"),
            "stt": stats.ms("speech_end", "stt_final"),
            "wait": stats.ms("stt_final", "turn_commit"),
            "llm": stats.ms("turn_commit", "llm_first_token"),
            "tts": stats.ms("llm_first_token", "tts_first_audio"),
        }
        self.hub.publish({
            "type": "turn",
            "user": stats.user_text,
            "agent": stats.answer,
            "interrupted": getattr(stats, "interrupted", False),
            "error": stats.error,
            "spoken_s": round(getattr(stats, "spoken_s", 0.0), 1),
            "latency": {k: round(v) for k, v in stages.items() if v is not None},
        })

    def ignored(self, text: str, reason: str) -> None:
        self.hub.publish({"type": "ignored", "text": text, "reason": reason})

    def notice(self, text: str, level: str = "info") -> None:
        self.hub.publish({"type": "notice", "text": text, "level": level})
