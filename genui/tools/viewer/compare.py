#!/usr/bin/env python3
"""Servidor local do comparador: serve a página, os dados (GET data) e guarda as escolhas (GET/POST choices).

  python3 compare.py --data <compare.json> --choices <choices.json> [--port 8001]
"""
import argparse
import functools
import json
import os
import subprocess
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, data, choices, **kwargs):
        self.data, self.choices = data, choices
        super().__init__(*args, directory=str(HERE), **kwargs)

    def log_message(self, *args):
        pass

    def _json(self, body):
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            self.path = "/compare.html"
        if path == "/data":
            return self._json(self.data.read_bytes())
        if path == "/choices":
            return self._json(self.choices.read_bytes() if self.choices.exists() else b"{}")
        return super().do_GET()

    def do_POST(self):
        if self.path != "/choices":
            return self.send_error(404)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        tmp = self.choices.with_suffix(".tmp")
        tmp.write_text(json.dumps(body, ensure_ascii=False, indent=1))
        os.replace(tmp, self.choices)
        return self._json(b"{}")


def build():
    subprocess.run(["../openui/node_modules/.bin/esbuild", "compare.jsx", "--bundle", "--minify", "--jsx=automatic",
                    "--outfile=dist/compare.js", "--log-level=warning", "--define:process.env.NODE_ENV=\"production\"",
                    "--loader:.woff=file", "--loader:.woff2=file", "--loader:.ttf=file", "--loader:.svg=file",
                    "--loader:.png=file"], cwd=HERE, check=True, env={**os.environ, "NODE_PATH": "../openui/node_modules"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--choices", type=Path, required=True)
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--build-only", action="store_true")
    args = ap.parse_args()
    build()
    if args.build_only:
        return
    handler = functools.partial(Handler, data=args.data.resolve(), choices=args.choices.resolve())
    print(f"Abra http://localhost:{args.port}  (Ctrl+C para parar)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), handler).serve_forever()


if __name__ == "__main__":
    main()
