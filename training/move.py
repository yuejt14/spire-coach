"""Moves a training from one computer to another on the home network, in any direction.
  On the computer that has it (after stopping it):  python move.py give RUN
  On the computer that gets it:                     python move.py fetch RUN     (asks for the address and the key; show-join-info.cmd shows both)
Single files from the lab folder are only copied:   python move.py lend FILE ...  and on the other computer  python move.py borrow
The game's own files, to a computer that cannot install the Windows version (such as a Mac), go the other way round, so that the sending PC
needs no opening in its firewall: on the computer that gets them  python move.py take-game,  then on the PC that has them  python move.py send-game --address ADDRESS
Everything is signed with the same key the helpers use. The old computer keeps its copy, marked MOVED so that it is not continued twice by mistake."""
import argparse
import hashlib
import hmac
import json
import os
import platform
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

from helper import Line
from hub import Hub, fingerprint, pack, sign, unpack
from worker import DOTNET, LAB

# PyTorch and train.py are loaded only for moving a training, so that a helper's own Python (which has no PyTorch) can lend, borrow and send the game.
# The game without graphics as it was built on one computer, so that all computers play with the very same build: the program
# file and the two small settings files beside it, for the games that think themselves (SimHostRun) and for those the graphics
# card answers (SimHostGpu). Nothing else that could run as a program may be lent.
BUILDS = tuple(f"{build}/bin/Release/net9.0/SimHost.{end}" for build in ("SimHostRun", "SimHostGpu") for end in ("dll", "deps.json", "runtimeconfig.json"))


def lendable(path):
    return path.suffix in (".pt", ".npz") or path.relative_to(LAB.resolve()).as_posix() in BUILDS

GAME_PORT = 8792  # beside the hub's, so that a running training is not disturbed

FILES = ("latest.pt", "log.jsonl", "tests.jsonl", "anchor.pt")  # anchor.pt: only with selfplay.py --guide-with start


def give(run, settings):
    import torch
    from train import alone
    folder = LAB / "runs" / run
    lock = alone(folder)  # noqa: F841 - refuses while the training runs
    old = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
    if (LAB / "game" / "sts2.dll").exists():
        old["rules"] = fingerprint(LAB, "inside")  # so that a computer without the game knows which helpers fit
    ready = folder / "moving.tmp"
    torch.save(old, ready)
    parts = {"latest.pt": ready.read_bytes()} | {n: (folder / n).read_bytes() for n in FILES[1:] if (folder / n).exists()}
    ready.unlink()
    if (LAB / "same_learning.pt").exists():
        parts["same_learning.pt"] = (LAB / "same_learning.pt").read_bytes()
    hub = Hub(settings, LAB)
    hub.parcel = pack(dict(run=run, decisions=old["decisions"]), {k: np.frombuffer(v, np.uint8) for k, v in parts.items()})
    print(f"{run} with {old['decisions']:,} decisions is ready to be fetched. Ctrl+C to cancel.", flush=True)
    while not hub.fetched:
        time.sleep(0.5)
    time.sleep(1)  # let the last answer leave
    (folder / "MOVED").write_text(time.strftime("%Y-%m-%d %H:%M"))
    hub.stop()
    print("It was fetched. This computer will not continue it by mistake now.", flush=True)


def lend(files, settings):
    parts = {}
    for name in files:
        path = (LAB / name).resolve()
        if not path.is_relative_to(LAB.resolve()) or not lendable(path):
            raise SystemExit(f"{name}: only models (.pt), games (.npz) and the build of the game without graphics ({', '.join(BUILDS)}) in the lab folder can be lent.")
        parts[path.relative_to(LAB.resolve()).as_posix()] = np.frombuffer(path.read_bytes(), np.uint8)
    hub = Hub(settings, LAB)
    hub.parcel = pack(dict(files=True), parts)
    print(f"{len(parts)} files are ready to be borrowed. Ctrl+C to cancel.", flush=True)
    while not hub.fetched:
        time.sleep(0.5)
    time.sleep(1)
    hub.stop()
    print("They were borrowed.", flush=True)


def borrow(settings, address):
    chosen = json.loads(settings.read_text())
    line = Line(dict(main_pc=[x.strip() for x in address.split(",")], port=chosen["port"], key=chosen["key"]))
    data = line.ask("GET", "/run")
    info, parts = unpack(data) if data else ({}, {})
    if not info.get("files"):
        raise SystemExit("That computer has no files to lend. Run move.py lend there first.")
    for name, content in parts.items():
        path = (LAB / name).resolve()
        if not path.is_relative_to(LAB.resolve()) or not lendable(path):
            raise SystemExit(f"{name} does not belong into the lab folder.")
        if path.exists():
            print(f"{name} is here already and stays as it is")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.tobytes())
        print(f"{name}: {len(content) / 1e6:.0f} MB")
    line.ask("POST", "/fetched", b"x")


def fetch(run, settings, address):
    chosen = json.loads(settings.read_text()) if settings.exists() else None
    address = address or input("Address of the computer that has the training: ").strip()
    if chosen is None:
        chosen = dict(listen="0.0.0.0", port=8791, key=input("Key: ").strip().lower())
    line = Line(dict(main_pc=[x.strip() for x in address.split(",") if x.strip()], port=chosen["port"], key=chosen["key"]))
    data = line.ask("GET", "/run")
    if data is None:
        raise SystemExit("That computer has nothing to give. Run move.py give there first.")
    info, parts = unpack(data)
    if info.get("run") != run:
        raise SystemExit(f"That computer gives {info.get('run', 'only files')}, not {run}.")
    folder = LAB / "runs" / run
    if folder.exists():
        from train import alone
        lock = alone(folder)  # refuses while the training runs here
        lock.close()
        folder.rename(folder.with_name(f"{run}-before-{time.strftime('%Y%m%d-%H%M%S')}"))
    folder.mkdir(parents=True)
    for name in FILES:
        if name in parts:
            (folder / name).write_bytes(parts[name].tobytes())
    if "same_learning.pt" in parts:
        (LAB / "same_learning.pt").write_bytes(parts["same_learning.pt"].tobytes())
    if not settings.exists():
        settings.write_text(json.dumps(chosen, indent=2))
        if os.name != "nt":
            settings.chmod(0o600)
    line.ask("POST", "/fetched", b"x")  # only now does the other computer mark its copy as moved
    print(f"{run} is here now, with {info['decisions']:,} decisions.")


def game_files():
    """The game's files in lab/game, without the copy of .NET that the Windows version brings along: the other computer has its own."""
    runtime = {f.name.lower() for f in (Path(DOTNET).parent / "shared" / "Microsoft.NETCore.App").glob("*/*") if f.is_file()}
    root = LAB / "game"
    return {f.relative_to(root).as_posix(): f for f in sorted(root.rglob("*")) if f.is_file() and f.name.lower() not in runtime}


def send_game(settings, address):
    """Sends the game's files to a computer that waits with take-game. Signed with the helpers' key; the files themselves are not secret, only private."""
    files = game_files()
    if "sts2.dll" not in files:
        raise SystemExit("lab/game holds no sts2.dll. Run get_game.py first.")
    chosen = json.loads(settings.read_text(encoding="utf-8-sig"))  # the helper's settings file or the hub's
    sums = {name: hashlib.sha256(f.read_bytes()).hexdigest() for name, f in files.items()}
    body = pack(dict(game=True, sums=sums), {name: np.frombuffer(f.read_bytes(), np.uint8) for name, f in files.items()})
    print(f"{len(files)} files, {sum(f.stat().st_size for f in files.values()) / 1e6:.1f} MB, parcel sha256 {hashlib.sha256(body).hexdigest()}, sts2.dll sha256 {sums['sts2.dll']}", flush=True)
    host, _, port = address.partition(":")
    line = Line(dict(main_pc=[host], port=int(port or GAME_PORT), key=chosen["key"], name=platform.node()))
    answer = line.ask("POST", "/game", body)
    print((answer or b"no answer").decode(errors="replace"))


def take_game(settings, port):
    """Waits for one parcel of game files from send-game, then stops. Writes only into lab/game, which must not exist yet, and never outside it."""
    key = json.loads(settings.read_text(encoding="utf-8-sig"))["key"]
    target = LAB / "game"
    if target.exists():
        raise SystemExit(f"{target} exists already and stays as it is. Move it aside first if it should be replaced.")
    done = []

    class Desk(BaseHTTPRequestHandler):
        def do_POST(self):
            name, when = self.headers.get("X-Name", "")[:40], self.headers.get("X-Time", "0")
            size = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(size) if 0 < size <= 1 << 28 else b""
            code, out = 200, b""
            if self.path != "/game" or not hmac.compare_digest(self.headers.get("X-Sign", ""), sign(key, "POST", self.path, name, when, body)):
                code, out = 403, b"wrong key"
            elif abs(time.time() - float(when)) > 900:
                code, out = 403, b"the clocks of the two PCs differ by more than 15 minutes"
            else:
                try:
                    out = keep(body).encode()
                    done.append(name)
                except (ValueError, KeyError, OSError) as problem:
                    code, out = 400, str(problem).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(out)))
            if code != 403:
                self.send_header("X-Sign", sign(key, "answer", when, out))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *args):
            pass

    def keep(body):
        info, parts = unpack(body)
        if not info.get("game") or "sts2.dll" not in parts or set(parts) != set(info["sums"]):
            raise ValueError("not a parcel of game files")
        new = target.with_name("game-new")
        if new.exists():
            raise ValueError(f"{new} exists already")
        for name in parts:
            if name.startswith(("/", "\\")) or ".." in Path(name).parts or not (new / name).resolve().is_relative_to(new.resolve()):
                raise ValueError(f"{name} would land outside the game folder")
        for name, content in parts.items():
            if hashlib.sha256(content.tobytes()).hexdigest() != info["sums"][name]:
                raise ValueError(f"{name} arrived damaged")
        for name, content in parts.items():
            path = new / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.tobytes())
        new.rename(target)  # only a complete folder gets the real name
        text = f"{len(parts)} files kept in lab/game, sts2.dll sha256 {info['sums']['sts2.dll']}"
        print(text, flush=True)
        return text

    server = HTTPServer(("0.0.0.0", port), Desk)
    print(f"waiting for the game's files on port {port} (send-game on the other PC). Ctrl+C to stop.", flush=True)
    while not done:
        server.handle_request()
    server.server_close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("give", "fetch", "lend", "borrow", "send-game", "take-game"))
    p.add_argument("names", nargs="*", help="the run, or the files to lend")
    p.add_argument("--address")
    p.add_argument("--hub", type=Path, default=LAB / "hub.json")
    p.add_argument("--port", type=int, default=GAME_PORT, help="for take-game")
    a = p.parse_args()
    if a.what in ("give", "fetch") and len(a.names) != 1 or a.what == "lend" and not a.names or a.what in ("borrow", "send-game") and not a.address:
        p.error("give and fetch need the name of one run, lend needs files, borrow and send-game need --address")
    if a.what == "give":
        give(a.names[0], a.hub)
    elif a.what == "fetch":
        fetch(a.names[0], a.hub, a.address)
    elif a.what == "lend":
        lend(a.names, a.hub)
    elif a.what == "send-game":
        send_game(a.hub, a.address)
    elif a.what == "take-game":
        take_game(a.hub, a.port)
    else:
        borrow(a.hub, a.address)
