#!/usr/bin/env python3
"""Serve the prototypes.

    ./serve.py              # start, print the links, open a browser
    ./serve.py --no-open    # just serve
    ./serve.py -p 9000      # a specific port

Both pages need a real server rather than file://:

  * the WebGL page reads an 11 MB binary buffer, which fetch() refuses over
    file:// (opaque origin, no CORS possible)
  * the plate page survives file:// only because its manifest loads through a
    <script> tag instead of fetch

Threaded, because the binary is big enough that a single-threaded server
stalls every image behind it. HTML and JS are sent no-store so an edit shows
up on reload; everything else uses ordinary conditional requests, so the 11 MB
buffer is not re-downloaded each time.
"""
import argparse
import functools
import http.server
import socket
import socketserver
import sys
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_PORT = 8765

PAGES = [
    ("continuous smoke, WebGL2",
     "prototypes/scrolling-train-smoke-webgl-v1.html",
     ["data/puff-table-v1.bin", "data/puff-table-v1.js"],
     ".venv/bin/python scripts/build_puff_table.py"),
    ("baked month plates",
     "prototypes/scrolling-train-smoke-months-v1.html",
     ["data/smoke-plates-v1.js"],
     ".venv/bin/python scripts/build_month_plates.py"),
]


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        if self.path.split("?")[0].endswith((".html", ".js")):
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_error(self, fmt, *args):
        pass          # log_request already reports the status; this duplicates it

    def log_message(self, fmt, *args):
        # one line per failure; successes are noise while iterating on a shader
        path = self.path.split("?")[0]
        if path == "/favicon.ico":
            return
        status = str(args[1]) if len(args) > 1 else ""
        if not status.startswith(("2", "3")):
            sys.stderr.write(f"  {path} -> {status}\n")


def free_port(start):
    for p in range(start, start + 40):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    return start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-p", "--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--page", type=int, default=1, choices=(1, 2),
                    help="which page to open: 1 continuous (default), 2 plates")
    a = ap.parse_args()

    port = free_port(a.port)
    if port != a.port:
        print(f"port {a.port} was busy, using {port}")

    base = f"http://127.0.0.1:{port}"
    print(f"\n  serving {ROOT}\n")
    missing_any = False
    for i, (label, page, needs, build) in enumerate(PAGES, 1):
        missing = [f for f in needs if not (ROOT / f).exists()]
        mark = "!" if missing else " "
        print(f"{mark} {i}. {label}\n     {base}/{page}")
        if missing:
            missing_any = True
            print(f"     missing {', '.join(missing)}")
            print(f"     build it with:  {build}")
    if missing_any:
        print()
    print("  ctrl-c to stop\n")

    socketserver.ThreadingTCPServer.allow_reuse_address = True
    handler = functools.partial(Handler, directory=str(ROOT))
    with socketserver.ThreadingTCPServer(("127.0.0.1", port), handler) as httpd:
        if not a.no_open:
            url = f"{base}/{PAGES[a.page - 1][1]}"
            threading.Timer(0.4, lambda: webbrowser.open(url)).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nstopped")


if __name__ == "__main__":
    main()
