# SPDX-FileCopyrightText: 2026 Simulation-Benchmarks
#
# SPDX-License-Identifier: MIT

"""
review_server.py

`review_table.py open outputs/<software>` -- the review in the browser. A
small web server on this computer only (127.0.0.1), standard library only:

    GET  /              the page (review_page.html)
    GET  /review.json   the tables (review_table.build_review)
    POST /save          the edited tables -> review_table.apply_tables
    GET  /review.xlsx   the same review as an Excel file
    POST /quit          stop the server (the page's Done button)
    POST /ping          the page is still open (every 15 s)
    POST /closing       the page is being closed or reloaded (sendBeacon)

The server stops by itself when the page is closed: a few seconds after
/closing with no new request (a reload asks again at once), or when no ping
has come for 3 minutes (a browser that never sent /closing).

Every request carries a random token from the address the page was opened
with, so no other web page can read or change the review.
"""

from __future__ import annotations

import json
import secrets
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import review_table  # noqa: E402

PAGE = SCRIPT_DIR / "review_page.html"
CLOSE_GRACE = 4.0      # seconds after the page closes (a reload comes back sooner)
SILENCE_LIMIT = 180.0  # seconds without any request from an open page


def make_handler(output_dir: Path, token: str, server_ref: dict):
    lock = threading.Lock()
    state = server_ref.setdefault("state", {"seen": None, "closing": None, "saving": False})

    def seen() -> None:
        state["seen"] = time.monotonic()
        state["closing"] = None

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet
            pass

        def _authorised(self) -> bool:
            query = parse_qs(urlparse(self.path).query)
            if self.headers.get("X-Review-Token") == token or query.get("t", [""])[0] == token:
                return True
            self.send_error(HTTPStatus.FORBIDDEN, "Open the address review_table.py printed.")
            return False

        def _send(self, body: bytes, ctype: str, status: int = 200, extra: dict | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data, status: int = 200) -> None:
            self._send(json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

        def do_GET(self):  # noqa: N802
            if not self._authorised():
                return
            seen()
            path = urlparse(self.path).path
            if path == "/":
                self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/review.json":
                with lock:
                    self._json(review_table.build_review(output_dir))
            elif path == "/review.xlsx":
                with lock:
                    xlsx = review_table.write_excel(output_dir)
                self._send(xlsx.read_bytes(),
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           extra={"Content-Disposition": 'attachment; filename="review.xlsx"'})
            elif path == "/picture":
                self._picture(parse_qs(urlparse(self.path).query).get("name", [""])[0])
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def _picture(self, name: str) -> None:
            """The geometry picture in the output folder (by its bare name, pictures only)."""
            name = Path(name).name
            kind = review_table.PICTURE_SUFFIXES.get(Path(name).suffix.lower())
            file = Path(output_dir) / name
            if not kind or not name or not file.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self._send(file.read_bytes(), kind, extra={
                "X-Content-Type-Options": "nosniff",
                "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; img-src data:"})

        def do_POST(self):  # noqa: N802
            path = urlparse(self.path).path
            if path == "/closing":  # sendBeacon cannot send headers: the token is in the address
                if parse_qs(urlparse(self.path).query).get("t", [""])[0] == token:
                    state["closing"] = time.monotonic()
                self.send_response(HTTPStatus.NO_CONTENT)
                self.end_headers()
                return
            if self.headers.get("X-Review-Token") != token:
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            seen()
            if path == "/ping":
                self.send_response(HTTPStatus.NO_CONTENT)
                self.end_headers()
                return
            if path == "/save":
                length = int(self.headers.get("Content-Length") or 0)
                tables = json.loads(self.rfile.read(length) or b"{}").get("tables") or {}
                state["saving"] = True
                with lock:
                    print("Saving the review ...", flush=True)
                    code, messages = review_table.apply_tables(output_dir, tables)
                    review_table.write_excel(output_dir)
                    print("\n".join(messages), flush=True)
                    self._json({"ok": code == 0, "messages": messages,
                                "review": review_table.build_review(output_dir)})
                state["saving"] = False
                seen()
            elif path == "/quit":
                self._json({"ok": True})
                threading.Thread(target=server_ref["server"].shutdown, daemon=True).start()
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def _watch(server_ref: dict) -> None:
    """Stop the server once the page is gone."""
    state = server_ref["state"]
    while True:
        time.sleep(1)
        if state["seen"] is None or state["saving"]:
            continue  # not opened yet, or busy rebuilding
        now = time.monotonic()
        closed = state["closing"] is not None and now - state["closing"] > CLOSE_GRACE
        if closed or now - state["seen"] > SILENCE_LIMIT:
            server_ref["closed_by_page"] = True
            server_ref["server"].shutdown()
            return


def serve(output_dir: Path, *, port: int = 0, open_browser: bool = True) -> None:
    output_dir = output_dir.resolve()
    review_table.load_run(output_dir)  # fail early, with a clear message
    token = secrets.token_urlsafe(16)
    server_ref: dict = {}
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(output_dir, token, server_ref))
    server_ref["server"] = server
    threading.Thread(target=_watch, args=(server_ref,), daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/?t={token}"
    print(f"Review of {output_dir}:\n    {url}\n"
          "Edit in the browser and press Save. Closing the page (or Done) ends this.", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    print("Review closed." + (" (The page was closed.)" if server_ref.get("closed_by_page") else ""))
