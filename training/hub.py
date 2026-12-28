"""Lets any number of other PCs play for a training. The main PC offers the latest model; helper PCs (helper.py) fetch it, play and send their games back.
Helpers come and go as they like: nothing has to be set up on the main PC for a new one, and the training never waits for them.
Every message is signed with a key that only these PCs know. Messages hold plain numbers, never anything that could run as a program."""
import hashlib
import hmac
import json
import secrets
import struct
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

VERSION = 1  # raise it when old helpers would no longer fit
KINDS = {"<f4", "<f2", "<i4", "<i2", "<i8", "|u1"}
MOST = 1 << 28  # bytes in one message


def new_key():
    """Easy to type: five groups of four, without letters that look alike."""
    return "-".join("".join(secrets.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(4)) for _ in range(5))


def pack(info, arrays=None):
    arrays = {k: np.ascontiguousarray(v) for k, v in (arrays or {}).items()}
    head = json.dumps(dict(info=info, arrays=[(k, v.dtype.str, v.shape) for k, v in arrays.items()])).encode()
    return struct.pack("<i", len(head)) + head + zlib.compress(b"".join(v.tobytes() for v in arrays.values()), 1)


def unpack(data):
    size = struct.unpack_from("<i", data)[0]
    head = json.loads(data[4:4 + size])
    unzip = zlib.decompressobj()
    body, at, arrays = unzip.decompress(data[4 + size:], MOST * 4), 0, {}
    for name, kind, shape in head["arrays"]:
        if kind not in KINDS:
            raise ValueError("unknown kind of numbers")
        count = int(np.prod(shape, dtype=np.int64))
        arrays[name] = np.frombuffer(body, kind, count, at).reshape(shape)
        at += count * np.dtype(kind).itemsize
    return head["info"], arrays


def sign(key, *parts):
    return hmac.new(key.encode(), b"\n".join(p if isinstance(p, bytes) else str(p).encode() for p in parts), hashlib.sha256).hexdigest()


def fingerprint(lab, design):
    """The same game and the same rules on every PC, or its games would teach something wrong."""
    h = hashlib.sha256()
    for path in ("game/sts2.dll", f"{'SimHostRun' if design == 'inside' else 'SimHostGpu'}/bin/Release/net9.0/SimHost.dll"):
        h.update((lab / path).read_bytes() if (lab / path).exists() else b"-")
    return h.hexdigest()[:16]


class Hub:
    def __init__(self, settings, lab, info=None):
        """settings: a small file with the port and the key; made here the first time."""
        if not settings.exists():
            settings.write_text(json.dumps(dict(listen="127.0.0.1", port=8791, key=new_key()), indent=2))  # 127.0.0.1 = this PC only, 0.0.0.0 = the home network too
        chosen = json.loads(settings.read_text())
        self.key, self.port = chosen["key"], chosen["port"]
        self.lab, self.info = lab, info
        self.lock = threading.Lock()
        self.order, self.model, self.games, self.helpers = None, b"", [], {}
        self.numbers = lab / "helpers.json"  # each PC keeps its number, so no two ever play the same runs
        self.known = json.loads(self.numbers.read_text()) if self.numbers.exists() else {}
        hub = self

        class Desk(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = 120

            def do_GET(self):
                hub._answer(self, b"")

            def do_POST(self):
                size = int(self.headers.get("Content-Length", 0))
                if 0 < size <= MOST:
                    hub._answer(self, self.rfile.read(size))
                else:
                    self.send_error(413)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer((chosen["listen"], self.port), Desk)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def offer(self, version, design, weights, level, lam):
        with self.lock:
            self.order = dict(version=version, design=design, level=level, lam=lam, rules=fingerprint(self.lab, design), hub=VERSION)
            self.model = pack(self.order, dict(weights=weights))

    def take(self, oldest):
        """All games that came in, without those played by a model that is too old."""
        with self.lock:
            games, self.games = self.games, []
        return [g[1:] for g in games if g[0] >= oldest]

    def status(self):
        now = time.time()
        with self.lock:
            return {n: dict(decisions=h["decisions"], speed=round(h["speed"]), quiet_for=round(now - h["seen"])) for n, h in self.helpers.items()}

    def _answer(self, desk, body):
        name, when, path = desk.headers.get("X-Name", "")[:40], desk.headers.get("X-Time", "0"), desk.path
        good = hmac.compare_digest(desk.headers.get("X-Sign", ""), sign(self.key, desk.command, path, name, when, body))
        code, out = 200, b""
        if not good or not name.isprintable() or not name:
            code, out = 403, b"wrong key"
        elif abs(time.time() - float(when)) > 900:
            code, out = 403, b"the clocks of the two PCs differ by more than 15 minutes"
        else:
            try:
                code, out = self._work(name, path, body)
            except (ValueError, KeyError, struct.error, zlib.error, TypeError) as problem:
                code, out = 400, str(problem).encode()
        desk.send_response(code)
        desk.send_header("Content-Length", str(len(out)))
        if good:
            desk.send_header("X-Sign", sign(self.key, "answer", when, out))
        desk.end_headers()
        desk.wfile.write(out)

    def _work(self, name, path, body):
        with self.lock:
            helper = self.helpers.setdefault(name, dict(decisions=0, speed=0.0, seen=0.0))
            helper["seen"] = time.time()
            if name not in self.known:
                self.known[name] = max(self.known.values(), default=-1) + 1
                self.numbers.write_text(json.dumps(self.known, indent=2))
        if path == "/hello":
            return 200, pack(dict(number=self.known[name], hub=VERSION, info=self.info))
        if path.startswith("/model/"):
            with self.lock:
                if self.order is None or self.order["version"] == int(path[7:]):
                    return 204, b""
                return 200, self.model
        if path == "/games":
            info, arrays = unpack(body)
            batch = {k[2:]: v.astype(np.float32) if v.dtype == np.float16 else v for k, v in arrays.items() if k.startswith("b.")}
            count = len(batch["actions"])
            if len(batch["counts"]) != 8 * count or not all(np.isfinite(v).all() for v in batch.values() if v.dtype == np.float32):
                raise ValueError("these games are damaged")
            with self.lock:
                self.games.append((int(info["version"]), batch, arrays["runs"], info["notes"]))
                del self.games[:-64]  # should the training pause, only the newest are worth keeping
                helper["decisions"] += count
                helper["speed"] = float(info["speed"])
            return 200, b"ok"
        return 404, b""

    def stop(self):
        self.server.shutdown()
        self.server.server_close()