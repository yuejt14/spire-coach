"""Makes the download that turns any Windows PC on the home network into a helper: unpack it there and double-click start-helper.cmd.
Nothing has to be installed on that PC, except the game in Steam: the folder brings its own .NET and Python, and takes the game's files from Steam at the first start.
It holds neither the game's files nor the key, so it may be shared. Make it again after the rules changed (a new build of src/SimHost).
  make_helper.py [--to FOLDER] [--graphics]   --graphics adds what the big designs need (several GB)"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy

from worker import LAB

ROOT = LAB.parent
START = r"""@echo off
rem Lets this PC play along for the training on the main PC. Close this window to stop.
title Slay the Spire helper
cd /d "%~dp0"
runtime\python\python.exe -u training\helper.py
pause
"""
GUIDE = """# Helper PC

This folder lets this PC play Slay the Spire 2 practice games for the training that runs on the main PC. It does not learn itself.

It needs a 64-bit Windows PC on the same home network, with Slay the Spire 2 installed in Steam (the same version as on the main PC). Nothing else is installed, no setting of the PC is changed, and your saves are not touched.

1. Unpack the whole folder, for example to C:\\StSTraining.
2. Double-click start-helper.cmd. The first time it asks for the main PC's address and the key; show-join-info.cmd on the main PC shows both.
3. It says "games are open" and then counts the decisions it sent. Close the window to stop, and start it again at any time.

The PC stays awake while the window is open. Keep a laptop plugged in.

## helper-settings.json
- main_pc: address or name of the main PC, or a list; the first one that answers is used
- games: how many games at once; 0 = one for every two processor threads. Fewer is quieter
- quiet: true = low-power mode (cooler, quieter, slower)
- name: how the main PC lists this PC; empty = its own computer name. Every helper needs a different name
- key: proves that this PC belongs to the training. Keep it private
- game_folder: only if the game is not found by itself

## If it does not work
- "Trying again": the main PC is off, no training with helpers is running, or its firewall does not let this PC in yet
- "do not have the same version": update the game in Steam and delete lab\\game here, or download the newest helper
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--to", type=Path, default=LAB / "helper")
    p.add_argument("--graphics", action="store_true")
    a = p.parse_args()
    shutil.rmtree(a.to, ignore_errors=True)
    a.to.mkdir(parents=True)

    def bring(source, target, *leave_out):
        shutil.copytree(source, a.to / target, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", *leave_out))

    (a.to / "training").mkdir()
    for name in ("hub", "helper", "worker", "actor", "nets", "get_game") + (("train", "model") if a.graphics else ()):  # actor.py needs the last two
        shutil.copy2(ROOT / "training" / f"{name}.py", a.to / "training")
    for build in ("SimHostRun", "SimHostGpu") if a.graphics else ("SimHostRun",):
        bring(LAB / build / "bin/Release/net9.0", f"lab/{build}/bin/Release/net9.0", "*.pdb")
    dotnet = Path(r"C:\Program Files\dotnet")
    newest = max((dotnet / "shared/Microsoft.NETCore.App").glob("9.*"), key=lambda f: [int(x) for x in f.name.split(".")])
    bring(newest, f"runtime/dotnet/shared/Microsoft.NETCore.App/{newest.name}")
    bring(dotnet / "host", "runtime/dotnet/host")
    for name in ("dotnet.exe", "LICENSE.txt", "ThirdPartyNotices.txt"):
        shutil.copy2(dotnet / name, a.to / "runtime/dotnet")
    bring(sys.base_prefix, "runtime/python", "Doc", "tcl", "Tools", "test", "idlelib", "site-packages", "Scripts", "include", "libs")
    packages = Path(numpy.__file__).parent.parent
    wanted = packages.iterdir() if a.graphics else [packages / "numpy", packages / "numpy.libs", *packages.glob("numpy-*.dist-info")]
    for item in wanted:
        if item.is_dir():
            bring(item, f"runtime/python/Lib/site-packages/{item.name}")
        else:
            shutil.copy2(item, a.to / "runtime/python/Lib/site-packages")
    settings = dict(main_pc="", port=8791, key="", name="", games=0, quiet=True, decisions_per_delivery=32768)
    (a.to / "helper-settings.json").write_text(json.dumps(settings, indent=2))
    (a.to / "start-helper.cmd").write_bytes(START.replace("\n", "\r\n").encode())
    (a.to / "README.md").write_text(GUIDE, encoding="utf-8")
    # A download that anyone may see must not carry the game or this PC's names.
    game = {f.name.lower() for f in (LAB / "game").iterdir() if f.is_file()} & {"sts2.dll", "godotsharp.dll", "0harmony.dll", "sentry.dll", "release_info.json"}
    private = [str(Path.home().name).encode(), json.loads((LAB / "hub.json").read_text())["key"].encode() if (LAB / "hub.json").exists() else b"\0no key"]
    for f in a.to.rglob("*"):
        if f.is_file():
            if f.name.lower() in game:
                raise SystemExit(f"{f} belongs to the game and must not be in the download.")
            if "site-packages" not in f.parts and any(x in f.read_bytes() for x in private):
                raise SystemExit(f"{f} holds a name or the key of this PC.")
    zipped = shutil.make_archive(str(a.to), "zip", a.to.parent, a.to.name)
    print(f"{zipped}: {Path(zipped).stat().st_size / 1e6:,.0f} MB")


if __name__ == "__main__":
    main()
