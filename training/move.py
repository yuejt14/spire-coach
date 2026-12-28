"""Moves a training from one computer to another on the home network, in any direction.
  On the computer that has it (after stopping it):  python move.py give RUN
  On the computer that gets it:                     python move.py fetch RUN     (asks for the address and the key; show-join-info.cmd shows both)
Single files from the lab folder are only copied:   python move.py lend FILE ...  and on the other computer  python move.py borrow
Everything is signed with the same key the helpers use. The old computer keeps its copy, marked MOVED so that it is not continued twice by mistake."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from helper import Line
from hub import Hub, fingerprint, pack, unpack
from train import alone
from worker import LAB

FILES = ("latest.pt", "log.jsonl", "tests.jsonl")


def give(run, settings):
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
        if not path.is_relative_to(LAB.resolve()) or path.suffix not in (".pt", ".npz"):
            raise SystemExit(f"{name}: only models (.pt) and games (.npz) in the lab folder can be lent.")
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
        if not path.is_relative_to(LAB.resolve()) or path.suffix not in (".pt", ".npz"):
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


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("give", "fetch", "lend", "borrow"))
    p.add_argument("names", nargs="*", help="the run, or the files to lend")
    p.add_argument("--address")
    p.add_argument("--hub", type=Path, default=LAB / "hub.json")
    a = p.parse_args()
    if a.what in ("give", "fetch") and len(a.names) != 1 or a.what == "lend" and not a.names or a.what == "borrow" and not a.address:
        p.error("give and fetch need the name of one run, lend needs files, borrow needs --address")
    if a.what == "give":
        give(a.names[0], a.hub)
    elif a.what == "fetch":
        fetch(a.names[0], a.hub, a.address)
    elif a.what == "lend":
        lend(a.names, a.hub)
    else:
        borrow(a.hub, a.address)
