"""Local server for the Nexa UI: static files and the live connection on ONE port.

- Binds to 127.0.0.1 only (never reachable from the network).
- A random token is generated per launch and must be in the URL (?token=...) for both the page
  and the WebSocket, so other programs on the PC can't read the conversation or send commands.
"""

from __future__ import annotations

import mimetypes
import secrets
from http import HTTPStatus
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from websockets.asyncio.server import serve
from websockets.datastructures import Headers
from websockets.http11 import Response

from ui.hub import Hub

WEB_DIR = Path(__file__).resolve().parent / "web"
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("image/svg+xml", ".svg")


def _response(status: HTTPStatus, body: bytes, content_type: str) -> Response:
    headers = Headers()
    headers["Content-Type"] = content_type
    headers["Content-Length"] = str(len(body))
    headers["Cache-Control"] = "no-store"
    headers["X-Content-Type-Options"] = "nosniff"
    return Response(status.value, status.phrase, headers, body)


class UIServer:
    def __init__(self, hub: Hub, host: str = "127.0.0.1", port: int = 0, web_dir: Path = WEB_DIR) -> None:
        self.hub = hub
        self.host = host
        self.port = port
        self.web_dir = web_dir.resolve()
        self.token = secrets.token_urlsafe(24)
        self._server = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/?token={self.token}"

    def _authorised(self, path: str) -> bool:
        query = parse_qs(urlsplit(path).query)
        return secrets.compare_digest(query.get("token", [""])[0], self.token)

    def _process_request(self, connection, request):
        path = urlsplit(request.path).path
        if path == "/ws":
            if not self._authorised(request.path):
                return _response(HTTPStatus.FORBIDDEN, b"forbidden", "text/plain")
            return None  # continue with the WebSocket handshake
        if path in ("/", "/index.html") and not self._authorised(request.path):
            return _response(HTTPStatus.FORBIDDEN, b"Open Nexa from its own window.", "text/plain")
        name = "index.html" if path in ("/", "") else path.lstrip("/")
        file = (self.web_dir / name).resolve()
        if self.web_dir not in file.parents or not file.is_file():  # no path traversal
            return _response(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
        content_type = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        if content_type.startswith("text/") or content_type.endswith("javascript"):
            content_type += "; charset=utf-8"
        return _response(HTTPStatus.OK, file.read_bytes(), content_type)

    async def start(self) -> None:
        self._server = await serve(self.hub.serve_client, self.host, self.port,
                                   process_request=self._process_request, max_size=2**20)
        self.port = self._server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
