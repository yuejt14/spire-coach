"""Runs on a helper PC: fetches the latest model from the main PC, plays, and sends the games back, until this window is closed.
Everything to choose is in helper-settings.json next to the start file. The same folder works on any number of PCs."""
import http.client
import json
import os
import platform
import socket
import time
from pathlib import Path

import numpy as np

from hub import VERSION, fingerprint, pack, sign, unpack
from worker import LAB, Workers

HOME = LAB.parent
HALF = ("card_data", "enemy_data", "power_amounts", "relic_amounts", "option_data", "globals")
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
        self.design, self.actor, self.net = design, None, None
        games = settings.get("games") or max(1, (os.cpu_count() or 4) // 2)
        if design != "inside":  # these are played on the graphics card, many games at once
            import torch
            from actor import Actor
            from nets import DESIGNS
            self.net = DESIGNS[design](info).cuda().eval()
            games = settings.get("games_with_graphics_card") or 2 * games
            self.actor = Actor(games, info)
            self.actor.net, self.torch = self.net, torch
        self.workers = Workers(games, "helper-", settings.get("quiet", True), self.actor)
        say(f"{games} games are open")

    def load(self, weights):
        if self.net is None:
            self.workers.each(lambda i, w: w.load(weights))
            return
        torch, at = self.torch, 0
        flat = torch.from_numpy(weights.copy()).cuda()
        with torch.no_grad():
            for p in self.net.parameters():
                p.copy_(flat[at:at + p.numel()].view_as(p))
                at += p.numel()

    def close(self):
        self.workers.stop()
        if self.actor:
            self.actor.stop()


def examine(table, line, version):
    """Plays its share of a test, if the main computer wants one. Every game copy asks for the next few runs by itself."""
    ask = lambda: patient(lambda: line.ask("GET", f"/test/{version}"), "Asking for tests")
    waiting = [ask()]  # one question for all; most of the time there is no test
    if waiting[0] is None:
        return

    def go(i, w):
        done = 0
        while not (HOME / "STOP").exists():
            piece = waiting.pop() if i == 0 and waiting else ask()
            if piece is None:
                break
            piece, _ = unpack(piece)
            runs, _ = w.test(0, piece["ascension"], piece["seed"], piece["count"])
            parcel = pack(piece, dict(runs=runs))
            patient(lambda: line.ask("POST", "/test", parcel), "Sending a test")
            done += piece["count"]
        return done
    done = sum(table.workers.each(go))
    if done:
        say(f"{done} test runs played for model {version}")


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
    table, order, sent, began, stop = None, dict(version=-1), 0, time.time(), HOME / "STOP"
    try:
        while not stop.exists():
            news = patient(lambda: line.ask("GET", f"/model/{order['version']}"), "Fetching the model")
            if news is not None:
                order, arrays = unpack(news)
                if order["rules"] != fingerprint(LAB, order["design"]) or order["hub"] != VERSION:
                    raise SystemExit(WRONG)
                if table is None or table.design != order["design"]:
                    if table:
                        table.close()
                    table = Table(order["design"], info, settings)
                table.load(arrays["weights"])
            if table is None:
                say("Connected. No training is running on the main PC yet; waiting.")
                time.sleep(5)
                continue
            examine(table, line, order["version"])
            t, count = time.time(), len(table.workers.all)
            share = max(256, int(settings.get("decisions_per_delivery", 32768)) // count)
            parts = table.workers.each(lambda i, w: w.collect(share, first + i % 64 * 1_000_000 + table.workers.restarts * 997, order["level"], order["lam"]))
            if table.actor and table.actor.problem:
                raise table.actor.problem
            if not parts:
                raise SystemExit("All games stopped. See the files in lab/logs.")
            batch = {k: np.concatenate([p[0][k] for p in parts]) for k in parts[0][0]}
            made = len(batch["actions"])
            batch = {k: v.astype(np.float16) if k in HALF else v.astype(np.int16) if v.dtype == np.int32 and np.abs(v).max(initial=0) < 32768 else v for k, v in batch.items()}
            arrays = {f"b.{k}": v for k, v in batch.items()} | dict(runs=np.concatenate([p[1] for p in parts]))
            parcel = pack(dict(version=order["version"], speed=made / (time.time() - t), notes=[p[2] for p in parts]), arrays)
            patient(lambda: line.ask("POST", "/games", parcel), "Sending the games")
            sent += made
            say(f"{sent:,} decisions sent, {sent / (time.time() - began):,.0f} per second, model {order['version']}, Ascension {order['level']}")
    except KeyboardInterrupt:
        pass
    finally:
        if table:
            table.close()
        say("stopped")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:  # stopped while still looking for the main PC
        say("stopped")