"""Nexa UI: local server security, live messages, settings, and the Stop / Mute / New chat controls."""

import asyncio
import json
import threading
import time
import urllib.error
import urllib.request

import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from agent.llm import Delta
from agent.memory import Memory
from agent.prompt import PromptBuilder
from app.desktop import DEFAULTS, clean_settings
from pipeline.events import TurnCommit
from pipeline.orchestrator import Orchestrator, TurnStats
from tests.test_step1_5 import FakePlayer, FakeTTS
from ui.hub import EventUI, Hub
from ui.server import UIServer


class ServerThread:
    """Runs a Hub + UIServer on a background asyncio loop, like the app does."""

    def __init__(self) -> None:
        self.hub = Hub()
        self.server = UIServer(self.hub)
        self.commands: list[dict] = []
        self.hub.on_command = self.commands.append
        self.ready = threading.Event()
        self.loop = None
        threading.Thread(target=lambda: asyncio.run(self._main()), daemon=True).start()
        assert self.ready.wait(5)

    async def _main(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.hub.loop = self.loop
        await self.server.start()
        self._stop = asyncio.Event()
        self.ready.set()
        await self._stop.wait()
        await self.server.stop()

    def close(self) -> None:
        self.loop.call_soon_threadsafe(self._stop.set)

    def get(self, path: str) -> tuple[int, str, bytes]:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.server.port}{path}") as response:
                return response.status, response.headers["Content-Type"], response.read()
        except urllib.error.HTTPError as error:
            return error.code, "", b""


@pytest.fixture
def server():
    s = ServerThread()
    yield s
    s.close()


def test_page_needs_the_token_and_files_are_served(server) -> None:
    token = server.server.token
    assert server.get("/")[0] == 403
    status, kind, body = server.get(f"/?token={token}")
    assert status == 200 and kind.startswith("text/html") and b"Nexa" in body
    assert server.get("/app.js")[1].startswith("text/javascript")
    assert server.get("/icon.ico")[0] == 200
    assert server.get("/../config/settings.py")[0] == 404  # no path traversal
    assert server.get("/%2e%2e/app/desktop.py")[0] == 404
    assert server.get("/nope.css")[0] == 404


def test_websocket_rejects_a_wrong_token_and_streams_events(server) -> None:
    async def run():
        port, token = server.server.port, server.server.token
        with pytest.raises(InvalidStatus):
            async with connect(f"ws://127.0.0.1:{port}/ws?token=wrong"):
                pass
        async with connect(f"ws://127.0.0.1:{port}/ws?token={token}") as ws:
            snapshot = json.loads(await ws.recv())
            assert snapshot["type"] == "snapshot" and snapshot["app"] == "Nexa"
            # a message published from another thread (like the engine) arrives
            threading.Thread(target=server.hub.publish, args=({"type": "state", "state": "thinking"},)).start()
            message = json.loads(await asyncio.wait_for(ws.recv(), 3))
            assert message["type"] == "state" and message["state"] == "thinking"
            await ws.send(json.dumps({"cmd": "interrupt"}))
            await ws.send("not json")  # ignored, must not break the connection
            await ws.send(json.dumps({"cmd": "mute", "muted": True}))
            for _ in range(50):
                if len(server.commands) >= 2:
                    break
                await asyncio.sleep(0.02)
        assert server.commands == [{"cmd": "interrupt"}, {"cmd": "mute", "muted": True}]

    asyncio.run(run())


def test_snapshot_remembers_state_history_and_settings() -> None:
    hub = Hub()
    ui = EventUI(hub)
    ui.state("speaking")
    stats = TurnStats("hello", answer="Hi there.", speech_end=1.0, final_ready=1.2, commit=1.9,
                      events={"llm_first_token": 1.95, "tts_first_audio": 2.2, "playback_start": 2.25})
    ui.turn_done(stats)
    hub.publish({"type": "settings", "settings": {"speed": 1.1}, "voices": ["af_heart"]})
    snap = json.loads(hub.snapshot_message())
    assert snap["state"] == "speaking"
    assert snap["history"][0]["user"] == "hello" and snap["history"][0]["agent"] == "Hi there."
    assert snap["history"][0]["latency"]["heard"] == 1250
    assert snap["settings"] == {"speed": 1.1, "voices": ["af_heart"]}
    hub.publish({"type": "cleared"})
    assert json.loads(hub.snapshot_message())["history"] == []


def test_settings_are_clamped_and_unknown_keys_dropped() -> None:
    result = clean_settings({"speed": 9, "silence_ms": 10, "theme": "neon", "evil": 1, "voice": "af_bella"}, DEFAULTS)
    assert result == {"speed": 1.4, "silence_ms": 400, "theme": "dark", "voice": "af_bella", "save_utterances": False,
                      "listen_test": False, "voice_id": True}
    assert clean_settings({"voice_id": "false"}, DEFAULTS)["voice_id"] is False
    assert clean_settings({"listen_test": True}, DEFAULTS)["listen_test"] is True
    assert clean_settings({"save_utterances": True}, DEFAULTS)["save_utterances"] is True
    assert clean_settings({"save_utterances": "yes please"}, DEFAULTS)["save_utterances"] is False
    assert clean_settings({"speed": "fast"}, DEFAULTS)["speed"] == DEFAULTS["speed"]


# ---- Stop / Mute / New chat in the engine -----------------------------------------------------

class SlowStream:
    def __init__(self) -> None:
        self.cancelled = threading.Event()
        self.stats: dict = {}

    def __iter__(self):
        for i in range(200):
            if self.cancelled.is_set():
                return
            yield Delta(content=f"word{i}. ")
            time.sleep(0.01)
        yield Delta(done=True)

    def cancel(self) -> None:
        self.cancelled.set()


class OneStreamLLM:
    def __init__(self) -> None:
        self.stream_obj = SlowStream()

    def stream(self, messages, tools=None):
        return self.stream_obj

    def cancel(self) -> None:
        self.stream_obj.cancel()


class QuietUI:
    def state(self, name): pass
    def user_partial(self, text): pass
    def user_final(self, text): pass
    def agent_start(self): pass
    def agent_delta(self, text): pass
    def turn_done(self, stats): pass


class DummyFrontend:
    muted = False
    emit = None


def test_stop_button_interrupts_the_answer_and_memory_keeps_only_what_was_said() -> None:
    llm = OneStreamLLM()
    frontend = DummyFrontend()
    orchestrator = Orchestrator(frontend, llm, PromptBuilder("Be brief.", 4096, 200), Memory(),
                                FakeTTS(), FakePlayer(), ui=QuietUI())
    result: list[TurnStats] = []
    thread = threading.Thread(target=lambda: result.append(orchestrator._respond(TurnCommit("tell me a story", 0, 0, 0))))
    thread.start()
    for _ in range(200):  # wait until it is speaking
        if orchestrator.state == "speaking":
            break
        time.sleep(0.01)
    time.sleep(0.1)
    orchestrator.interrupt()
    thread.join(5)
    stats = result[0]
    assert stats.interrupted and llm.stream_obj.cancelled.is_set()
    assert 0 < len(stats.answer.split()) < 200
    assert orchestrator.memory.turns[0].content == "tell me a story"
    orchestrator.set_muted(True)
    assert frontend.muted
    orchestrator.new_conversation()
    assert orchestrator.memory.turns == []
    orchestrator.close()


def test_interrupt_when_idle_does_nothing() -> None:
    orchestrator = Orchestrator(DummyFrontend(), OneStreamLLM(), PromptBuilder("x", 4096, 200), Memory(),
                                FakeTTS(), FakePlayer(), ui=QuietUI())
    orchestrator.interrupt()  # state is "listening": must not raise or cancel anything
    assert not orchestrator._interrupted
    orchestrator.close()


def test_capture_takes_the_startup_sentence_out_of_the_conversation() -> None:
    from ui.hub import EventUI, Hub

    hub = Hub()
    ui = EventUI(hub)
    got = []
    ui.capture = lambda kind, text: got.append((kind, text))
    ui.user_partial("Hello")
    ui.user_final("Hello Nexa.")
    ui.heard("Hello Nexa.", [])
    assert got == [("partial", "Hello"), ("final", "Hello Nexa.")]
    assert hub.snapshot["history"] == []
    ui.capture = None
    ui.user_final("What time is it?")  # after the check: the normal conversation again
