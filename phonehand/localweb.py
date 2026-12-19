"""The two local pages (panel.py, fleet/console.py) drive a robot and hold an API key in memory, so only the
user's own page may talk to them.

Listening on 127.0.0.1 is not enough: any web site open in the same browser can send requests to
127.0.0.1 (a "simple" cross-site POST needs no permission), and a DNS-rebinding site can even read the
answers.  Every request is therefore checked here:

* Host must be 127.0.0.1:<port> or localhost:<port> (defeats DNS rebinding);
* a browser-sent Origin, if any, must be that same address (cross-site requests are refused);
* a POST must be Content-Type: application/json (a cross-site page cannot send that without a CORS
  preflight, which these servers never approve) and at most 1 MB;
* pages are served with a Content-Security-Policy: scripts may only fetch from their own server, images
  only come from it or inline.  This is defence in depth, not a guarantee: the pages need inline script, so
  injected markup with an inline handler could still navigate away carrying data.  The real protection
  against injection is that the pages show every server-supplied text as plain text (escaped), and the
  API key field is cleared once the key has been accepted.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler
from typing import Callable, Optional, TypeVar

T = TypeVar("T")


def with_deadline(fn: Callable[[], T], seconds: float, what: str = "请求") -> T:
    """Run fn with an overall time limit (a socket timeout limits each read only: a server that drips one byte
    every few seconds would otherwise hold the page at "连接中…" for ever)."""
    box: dict = {}

    def run():
        try:
            box["v"] = fn()
        except BaseException as e:                               # noqa: BLE001 - re-raised below
            box["e"] = e
    th = threading.Thread(target=run, daemon=True)
    th.start()
    th.join(seconds)
    if th.is_alive():
        raise TimeoutError(f"{what}超过 {seconds:.0f} 秒没有完成")
    if "e" in box:
        raise box["e"]
    return box["v"]

CSP = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data:; "
       "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
MAX_BODY = 1 << 20


class BadRequest(ValueError):
    pass


class LocalHandler(BaseHTTPRequestHandler):
    """Subclasses implement get(path) and post(path, data: dict)."""

    def log_message(self, *a):
        pass

    # ------------------------------------------------------------------ checks
    def _own(self) -> set:
        port = self.server.server_address[1]
        return {f"127.0.0.1:{port}", f"localhost:{port}"}

    def _allowed(self) -> Optional[str]:
        """None if the request comes from the user's own page, else the reason it is refused."""
        if (self.headers.get("Host") or "").strip().lower() not in self._own():
            return "bad Host"
        origin = self.headers.get("Origin")
        if origin is not None and origin.strip().lower() not in {"http://" + h for h in self._own()}:
            return "foreign Origin"
        site = self.headers.get("Sec-Fetch-Site")
        if site is not None and site not in ("same-origin", "none"):
            # following a link to the page itself is fine (it changes nothing; framing is refused by the CSP)
            nav = (self.command == "GET" and self.path == "/" and self.headers.get("Sec-Fetch-Mode") == "navigate"
                   and self.headers.get("Sec-Fetch-Dest") == "document")
            if not nav:
                return "cross-site request"
        return None

    def read_json(self) -> dict:
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            raise BadRequest("Content-Type must be application/json")
        try:
            n = int(self.headers.get("Content-Length", 0))
        except ValueError:
            raise BadRequest("bad Content-Length") from None
        if n < 0 or n > MAX_BODY:
            raise BadRequest("request too large")
        try:
            d = json.loads(self.rfile.read(n) or b"{}")
        except (ValueError, UnicodeDecodeError, RecursionError):
            raise BadRequest("request body is not valid JSON") from None
        if not isinstance(d, dict):
            raise BadRequest("request body must be a JSON object")
        return d

    # ------------------------------------------------------------------ replies
    def send(self, code: int, body: bytes, ctype: str = "application/json; charset=utf-8") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        if ctype.startswith("text/html"):
            self.send_header("Content-Security-Policy", CSP)
            self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def json(self, d: dict, code: int = 200) -> None:
        self.send(code, json.dumps(d, ensure_ascii=False).encode())

    # ------------------------------------------------------------------ dispatch
    def do_GET(self):
        why = self._allowed()
        if why:
            return self.send(403, f"拒绝：只接受本机这个页面自己的请求（{why}）。请在地址栏直接打开 http://127.0.0.1:{self.server.server_address[1]}/".encode(),
                             "text/plain; charset=utf-8")
        self.get(self.path)

    def do_POST(self):
        why = self._allowed()
        if why:
            return self.send(403, f"拒绝：只接受本机这个页面自己的请求（{why}）".encode(), "text/plain; charset=utf-8")
        try:
            d = self.read_json()
        except BadRequest as e:
            return self.json({"ok": False, "error": str(e)}, 400)
        try:
            self.post(self.path, d)
        except Exception as e:                                   # noqa: BLE001 - reported to the page
            self.json({"ok": False, "error": str(e) or type(e).__name__})

    def get(self, path: str) -> None:                            # pragma: no cover - overridden
        self.send(404, b"")

    def post(self, path: str, d: dict) -> None:                  # pragma: no cover - overridden
        self.send(404, b"")
