"""Lets any number of other PCs play for a training. The main PC offers the latest model; helper PCs (helper.py) fetch it, play and send their games back.
Helpers come and go as they like: nothing has to be set up on the main PC for a new one, and the training never waits for them.
Every message is signed with a key that only these PCs know. Messages hold plain numbers, never anything that could run as a program."""
import hashlib
import hmac
import json
import os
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


HALF = ("card_data", "enemy_data", "power_amounts", "relic_amounts", "option_data", "globals")


def smaller(batch):
    """The same games in about half the space."""
    return {k: v.astype(np.float16) if k in HALF else v.astype(np.int16) if v.dtype == np.int32 and np.abs(v).max(initial=0) < 32768 else v for k, v in batch.items()}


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
    build = os.environ.get("SIM_BUILD", "")  # another build of the game copies, as worker.py starts it then
    for path in ("game/sts2.dll", f"{'SimHostRun' if design == 'inside' else 'SimHostGpu'}{build}/bin/Release/net9.0/SimHost.dll"):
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
        self.exam, self.parcel, self.fetched = None, None, False
        self.keep = 1 << 21  # decisions kept waiting at most; a training that takes fewer a round may lower it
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

        class Server(ThreadingHTTPServer):
            request_queue_size = 128  # the usual 5 is too few when every game copy of a helper asks at once
            daemon_threads = True

        self.server = Server((chosen["listen"], self.port), Desk)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def offer(self, version, design, weights, level, lam, rules=None):
        """rules: for a main computer without the game, the ones the training was started with."""
        with self.lock:
            self.order = dict(version=version, design=design, level=level, lam=lam, rules=rules or fingerprint(self.lab, design), hub=VERSION)
            self.model = pack(self.order, dict(weights=weights))

    def take(self, oldest, newest=None):
        """All games that came in, without those played by a model that is too old. newest: also without those of a later
        version than this training has reached (played for a training that was ended and went on from an older save, or for another one)."""
        with self.lock:
            games, self.games = self.games, []
        return [g[1:] for g in games if g[0] >= oldest and (newest is None or g[0] <= newest)]

    def put(self, version, batch, runs, notes, own=False):
        """Games to learn from. own: played on this computer."""
        with self.lock:
            self.games.append((version, batch, runs, notes, own))
            waiting = sum(len(g[1]["actions"]) for g in self.games)
            while waiting > self.keep:  # should the training pause, only the newest are worth keeping
                waiting -= len(self.games.pop(0)[1]["actions"])

    def wait(self, oldest, least, over):
        """For a main computer that plays nothing itself: the next round of games, as soon as there are enough. None if the training is over first."""
        games, count, told = [], 0, time.time()
        while count < least:
            if over():
                return None
            new = self.take(oldest)
            games += new
            count += sum(len(g[0]["actions"]) for g in new)
            if new:
                told = time.time()
            elif time.time() - told > 300:
                print("waiting for a helper to play", flush=True)
                told = time.time()
            time.sleep(0.2)
        while len(games) > 1 and count - len(games[0][0]["actions"]) >= 2 * least:  # more than this computer can study: leave out the oldest
            count -= len(games.pop(0)[0]["actions"])
        return games

    def test(self, ascension, first_seed, count, over, piece=10):
        """Lets the helpers play numbered test runs with the model on offer. The runs are the same however many helpers share them."""
        seeds = range(first_seed, first_seed + count, piece)
        with self.lock:
            exam = self.exam = dict(version=self.order["version"], ascension=ascension, todo=[(s, min(piece, first_seed + count - s)) for s in seeds], given={}, done={}, news=time.time())
        while len(exam["done"]) < len(seeds) and not over() and time.time() - exam["news"] < 600:
            time.sleep(0.2)
        with self.lock:
            self.exam = None
        return np.concatenate([exam["done"][s] for s in seeds]) if len(exam["done"]) == len(seeds) else None

    def piece(self, version):
        with self.lock:
            return self._next_piece(version)

    def done(self, piece, runs):
        with self.lock:
            exam = self.exam
            if exam and (exam["version"], exam["ascension"]) == (piece["version"], piece["ascension"]) and piece["seed"] in exam["given"]:
                exam["done"][piece["seed"]] = runs
                exam["news"] = time.time()

    def _next_piece(self, version):
        exam, now = self.exam, time.time()
        if exam is None or exam["version"] != version:
            return None
        if exam["todo"]:
            seed, count = exam["todo"].pop(0)
        else:  # a helper that left took its piece along: someone else plays it
            late = [(s, c) for s, (c, when) in exam["given"].items() if s not in exam["done"] and now - when > 180]
            if not late:
                return None
            seed, count = late[0]
        exam["given"][seed] = (count, now)
        return dict(version=version, ascension=exam["ascension"], seed=seed, count=count)

    def same_rules(self, info):
        """Whether games or a test were played with the rules of this training. Helpers before this check send no rules and are taken at their word."""
        rules = info.get("rules")
        with self.lock:
            return rules is None or (self.order is not None and rules == self.order["rules"])

    def refuse(self, helper):
        """Games or a test played with another build or game version, for example the last games of a helper that was stopped for an update.
        Answered with "refused" instead of an error, so that the helper drops them instead of sending them again."""
        with self.lock:
            helper["refused"] = helper.get("refused", 0) + 1
        return 200, b"refused: these were played with other rules"

    def status(self):
        now = time.time()
        with self.lock:
            return {n: dict(decisions=h["decisions"], speed=round(h["speed"]), quiet_for=round(now - h["seen"])) | ({"refused": h["refused"]} if h.get("refused") else {})
                    for n, h in self.helpers.items()}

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
            helper = self.helpers.setdefault(name, dict(decisions=0, speed=0.0, seen=0.0, refused=0))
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
        if path.startswith("/test/"):
            piece = self.piece(int(path[6:]))
            return (200, pack(piece)) if piece else (204, b"")
        if path == "/test":
            info, arrays = unpack(body)
            if not self.same_rules(info):
                return self.refuse(helper)
            runs = arrays["runs"]
            if runs.ndim != 2 or runs.dtype != np.float32 or not np.isfinite(runs).all():
                raise ValueError("this test is damaged")
            self.done(info, runs)
            return 200, b"ok"
        if path == "/run":
            if self.parcel is None:
                return 204, b""
            return 200, self.parcel
        if path == "/fetched":
            self.fetched = self.parcel is not None
            return 200, b"ok"
        if path == "/games":
            info, arrays = unpack(body)
            if not self.same_rules(info):
                return self.refuse(helper)
            batch = {k[2:]: v.astype(np.float32) if v.dtype == np.float16 else v.astype(np.int32) if v.dtype == np.int16 else v for k, v in arrays.items() if k.startswith("b.")}
            count = len(batch["actions"])
            if len(batch["counts"]) != 8 * count or not all(np.isfinite(v).all() for v in batch.values() if v.dtype == np.float32):
                raise ValueError("these games are damaged")
            self.put(int(info["version"]), batch, arrays["runs"], info["notes"])
            with self.lock:
                helper["decisions"] += count
                helper["speed"] = float(info["speed"])
            return 200, b"ok"
        return 404, b""

    def stop(self):
        self.server.shutdown()
        self.server.server_close()