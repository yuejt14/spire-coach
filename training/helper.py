"""Runs on a helper PC: fetches the latest model from the main PC, plays, and sends the games back, until this window is closed.
Everything to choose is in helper-settings.json next to the start file. The same folder works on any number of PCs."""
import http.client
import json
import os
import platform
import socket
import threading
import time
from pathlib import Path

import numpy as np

from hub import VERSION, fingerprint, pack, sign, smaller, unpack
from worker import LAB, Players, Workers

HOME = LAB.parent
WRONG = ("This PC and the main PC do not have the same version of the game or of this helper. "
         "Update the game in Steam and delete the folder lab\\game here, or download the newest helper.")
SETTINGS = Path(os.environ.get("HELPER_SETTINGS", HOME / "helper-settings.json"))


class Line:
    """The connection to the main PC. Every question and every answer is signed."""

    def __init__(self, settings):
        hosts = settings["main_pc"]
        self.hosts = [hosts] if isinstance(hosts, str) else list(hosts)  # its name and its address; whichever answers
        self.port, self.key = settings["port"], settings["key"]
        self.name = settings.get("name") or platform.node()

    def ask(self, method, path, body=b""):
        hosts, problems = list(self.hosts), []
        for host in hosts[:1] * 2 + hosts[1:]:  # the one that worked last gets a second chance before the others are tried
            try:
                answer = self._ask(host, method, path, body)
                self.hosts = [host] + [h for h in hosts if h != host]  # the one that works goes first
                return answer
            except (OSError, http.client.HTTPException) as problem:
                problems.append(f"{host}: {problem or type(problem).__name__}")
        raise OSError("; ".join(problems))

    def _ask(self, host, method, path, body):
        when = str(int(time.time()))
        link = http.client.HTTPConnection(host, self.port, timeout=4)  # a computer at home answers at once or is off
        try:
            link.connect()
            link.sock.settimeout(60)  # but it may need a while for its answer
            link.request(method, path, body, {"X-Name": self.name, "X-Time": when, "X-Sign": sign(self.key, method, path, self.name, when, body)})
            answer = link.getresponse()
            data = answer.read()
            if answer.status == 403:
                raise SystemExit(f"The main PC refused: {data.decode(errors='replace')}. Check the key in helper-settings.json.")
            if answer.status not in (200, 204, 404):  # 404: an older main PC that does not know this question
                raise OSError(f"the main PC answered {answer.status} {data[:200]!r}")
            if answer.getheader("X-Sign") != sign(self.key, "answer", when, data):
                raise SystemExit("The answer did not come from the main PC.")
            return data if answer.status == 200 else None
        finally:
            link.close()


def say(text):
    print(f"{time.strftime('%H:%M:%S')}  {text}", flush=True)


def prepare():
    """The first start asks for the main PC, and takes the game's files from this PC's own Steam copy."""
    settings = json.loads(SETTINGS.read_text(encoding="utf-8-sig"))
    if not settings["main_pc"] or not settings["key"]:
        print("First start. On the main PC, show-join-info.cmd shows both answers.")
        settings["main_pc"] = settings["main_pc"] or [x.strip() for x in input("Address of the main PC: ").split(",") if x.strip()]
        settings["key"] = settings["key"] or input("Key: ").strip().lower()
        SETTINGS.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    if not (LAB / "game" / "sts2.dll").exists():
        import get_game
        get_game.build(settings.get("game_folder"))
    return settings


def stay_awake():
    """No sleep while helping. Only for as long as this program runs; no setting is changed."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint32(0x80000001))


def patient(call, what):
    """Tries until it works, so a sleeping main PC or a lost network only means a pause."""
    wait = 5
    while True:
        try:
            return call()
        except (OSError, http.client.HTTPException, socket.timeout) as problem:
            say(f"{what} did not work ({problem}). Trying again in {wait} s.")
            until = time.time() + wait
            while time.time() < until:
                if (HOME / "STOP").exists():
                    raise KeyboardInterrupt
                time.sleep(0.5)
            wait = min(60, wait * 2)


class Table:
    """The game copies on this PC, set up for the design that is being trained."""

    def __init__(self, design, info, settings):
        self.design, self.actor, self.net, self.brain = design, None, None, None
        games = settings.get("games") or max(1, (os.cpu_count() or 4) // 2)
        if design != "inside":  # these are played on the graphics card, many games at once
            import torch
            from actor import Actor
            from nets import DESIGNS
            self.net, self.torch = DESIGNS[design](info).eval(), torch
            games = settings.get("games_with_graphics_card") or 2 * games
            self.actor = Actor(games, info)
            if torch.cuda.is_available():
                self.net = self.net.cuda()
                self.actor.net = self.net
            else:  # a Mac: its graphics chip answers in MLX, from the weights kept in the PyTorch model here
                import sys
                sys.path.insert(0, str(Path(__file__).resolve().parent / "mac"))
                try:
                    import brain_mlx
                except ImportError:
                    raise SystemExit("This training's model needs a graphics card to play: NVIDIA's (PyTorch with CUDA), or a Mac's with MLX and the folder training/mac.") from None
                if design != "cards":
                    raise SystemExit(f"On a Mac only the card-by-card design is played with the graphics chip, not '{design}'.")
                self.brain = self.actor.net = brain_mlx.MlxBrain(self.net, info)
        self.workers = Workers(games, "helper-", settings.get("quiet", True), self.actor)
        say(f"{games} games are open")

    def load(self, weights):
        if self.net is None:
            self.workers.each(lambda i, w: w.load(weights))
            return
        torch, at = self.torch, 0
        flat = torch.from_numpy(weights.copy()).to(next(self.net.parameters()).device)
        with torch.no_grad():
            for p in self.net.parameters():
                p.copy_(flat[at:at + p.numel()].view_as(p))
                at += p.numel()
        if self.brain:
            self.brain.load(self.brain.from_torch(self.net))

    def close(self):
        self.workers.stop()
        if self.actor:
            self.actor.stop()


class Basket:
    """Between the game copies, which never wait, and the line to the main computer."""

    def __init__(self, line, most):
        self.line, self.most = line, most
        self.lock, self.games, self.pieces, self.exam, self.tested = threading.Lock(), [], [], None, 0
        self.rules = None  # the fingerprint of the model's rules, sent along so that the main PC can refuse games of another build

    def look(self, version):
        """One question for all game copies: is a test wanted? Most of the time there is none."""
        if self.exam != version:
            piece = self._ask(version)
            if piece:
                with self.lock:
                    self.pieces.append(piece)
                    self.exam = version

    def _ask(self, version):
        answer = patient(lambda: self.line.ask("GET", f"/test/{version}"), "Asking for tests")
        return unpack(answer)[0] if answer else None

    def piece(self, version):
        with self.lock:
            if self.exam != version:
                return None
            if self.pieces:
                return self.pieces.pop()
        piece = self._ask(version)
        if piece is None:
            with self.lock:
                self.exam = None
        return piece

    def done(self, piece, runs):
        parcel = pack(piece | dict(rules=self.rules), dict(runs=runs))
        patient(lambda: self.line.ask("POST", "/test", parcel), "Sending a test")
        with self.lock:
            self.tested += piece["count"]

    def put(self, version, batch, runs, notes, own=True):
        with self.lock:
            self.games.append((version, batch, runs, notes))
            while sum(len(g[1]["actions"]) for g in self.games) > self.most:  # the main computer is away: only the newest are worth keeping
                self.games.pop(0)

    def ready(self):
        with self.lock:
            return sum(len(g[1]["actions"]) for g in self.games)

    def parcels(self, seconds):
        """Everything that was played since the last delivery, one parcel for each model."""
        with self.lock:
            games, self.games = self.games, []
        for version in sorted({g[0] for g in games}):
            mine = [g for g in games if g[0] == version]
            batch = {k: np.concatenate([g[1][k] for g in mine]) for k in mine[0][1]}
            made = len(batch["actions"])
            arrays = {f"b.{k}": v for k, v in smaller(batch).items()} | dict(runs=np.concatenate([g[2] for g in mine]))
            yield made, pack(dict(version=version, rules=self.rules, speed=made / max(0.1, seconds), notes=[n for g in mine for n in g[3]]), arrays)


def main():
    settings = prepare()
    line = Line(settings)
    stay_awake()
    say(f"{line.name} helps {line.hosts[0]}. Close this window to stop.")
    (HOME / "STOP").unlink(missing_ok=True)
    hello, _ = unpack(patient(lambda: line.ask("GET", "/hello"), "Reaching the main PC"))
    if hello["hub"] != VERSION:
        raise SystemExit(WRONG)
    # Every helper has its own range of runs, and starts somewhere else in it each time.
    first = 950_000_000 + hello["number"] % 16 * 64_000_000 + int(time.time()) % 900_000
    info = hello["info"]
    each = max(4096, int(settings.get("decisions_per_delivery", 32768)))
    table, players, order, sent, stop = None, None, dict(version=-1), 0, HOME / "STOP"
    basket, began, last = Basket(line, 8 * each), time.time(), time.time()

    def deliver():
        nonlocal sent, last
        now = time.time()
        for made, parcel in basket.parcels(now - last):
            answer = patient(lambda: line.ask("POST", "/games", parcel), "Sending the games")
            if answer and answer.startswith(b"refused"):
                say(f"{made:,} decisions were not taken: {answer.decode(errors='replace')}")
                continue
            sent += made
        last = now

    try:
        while not stop.exists():
            news = patient(lambda: line.ask("GET", f"/model/{order['version']}"), "Fetching the model")
            if news is not None:
                order, arrays = unpack(news)
                if order["rules"] != fingerprint(LAB, order["design"]) or order["hub"] != VERSION:
                    raise SystemExit(WRONG)
                basket.rules = order["rules"]
                if table is None or table.design != order["design"]:
                    if table:
                        players.stop()
                        table.close()
                    table = Table(order["design"], info, settings)
                    # Only the first seed after a start counts; from there each game copy takes the next ones.
                    players = Players(table.workers, basket, lambda i: first + i % 64 * 1_000_000 + table.workers.restarts * 997, max(256, each // len(table.workers.all)))
                    began = last = time.time()
                if table.net is not None:
                    table.load(arrays["weights"])
                players.offer(order["version"], arrays["weights"] if table.net is None else None, order["level"], order["lam"])
            if table is None:
                say("Connected. No training is running on the main PC yet; waiting.")
                time.sleep(5)
                continue
            basket.look(order["version"])
            asked = time.time()
            while basket.ready() < each and time.time() - asked < 15 and not stop.exists() and not players.problem:
                time.sleep(0.1)
            if players.problem or (table.actor and table.actor.problem):
                raise players.problem or table.actor.problem
            if basket.ready() >= each:
                deliver()
                say(f"{sent:,} decisions sent, {sent / (time.time() - began):,.0f} per second, model {order['version']}, Ascension {order['level']}" + (f", {basket.tested} test runs" if basket.tested else ""))
    except KeyboardInterrupt:
        pass
    finally:
        if table:
            players.stop()
            if stop.exists() and basket.ready():  # stopped politely: hand in what is finished
                try:
                    for made, parcel in basket.parcels(time.time() - last):
                        line.ask("POST", "/games", parcel)
                except (OSError, http.client.HTTPException):
                    pass
            table.close()
        say("stopped")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:  # stopped while still looking for the main PC
        say("stopped")