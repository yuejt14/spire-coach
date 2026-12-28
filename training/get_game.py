"""Builds lab/game, what the practice environment needs, from this PC's own Steam copy of Slay the Spire 2. Only reads the Steam folder.
  get_game.py [folder of the game]"""
import re
import shutil
import struct
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent / "lab"
NAME = "Slay the Spire 2"


def find():
    """Looks in every Steam library of this PC."""
    import winreg
    places = [Path(r"C:\Program Files (x86)\Steam")]
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:
            places.insert(0, Path(winreg.QueryValueEx(key, "SteamPath")[0]))
    except OSError:
        pass
    for steam in list(places):
        listing = steam / "steamapps" / "libraryfolders.vdf"
        if listing.exists():
            places += [Path(p.replace("\\\\", "\\")) for p in re.findall(r'"path"\s+"([^"]+)"', listing.read_text(encoding="utf-8"))]
    for place in places:
        game = place / "steamapps" / "common" / NAME
        if (game / "SlayTheSpire2.pck").exists():
            return game
    return None


def texts(package, target):
    """Copies the English text tables out of the game's package file."""
    target.mkdir(parents=True, exist_ok=True)
    found = 0
    with open(package, "rb") as f:
        if f.read(4) != b"GDPC":
            raise SystemExit(f"{package} is not a package file of the game.")
        version, *_ = struct.unpack("<4I", f.read(16))
        flags, base = struct.unpack("<IQ", f.read(12))
        if version >= 3:
            f.seek(struct.unpack("<Q", f.read(8))[0])
        else:
            f.read(64)
        entries = []
        for _ in range(struct.unpack("<I", f.read(4))[0]):
            name = f.read(struct.unpack("<I", f.read(4))[0]).rstrip(b"\0").decode().replace("res://", "")
            at, size = struct.unpack("<QQ", f.read(16))
            f.read(20)
            entries.append((name, at, size))
        for name, at, size in entries:
            if name.startswith("localization/eng/") and name.endswith(".json"):
                f.seek(base + at if flags & 2 or version >= 3 else at)
                (target / Path(name).name).write_bytes(f.read(size))
                found += 1
    if not found:
        raise SystemExit("No text was found in the game's package file.")
    return found


def build(game=None, target=LAB / "game"):
    game = Path(game) if game else find()
    if game is None or not game.exists():
        raise SystemExit(f"{NAME} was not found on this PC. Install it in Steam first (it does not have to be started).")
    data = next(iter(sorted(game.glob("data_sts2_windows*"))), None)
    if data is None:
        raise SystemExit(f"{game} does not look like the Windows version of the game.")
    new = target.with_name(target.name + "-new")  # only complete folders get the real name
    shutil.rmtree(new, ignore_errors=True)
    new.mkdir(parents=True)
    for f in data.iterdir():
        if f.is_file():
            shutil.copy2(f, new)
    shutil.copy2(game / "release_info.json", new)
    count = texts(game / "SlayTheSpire2.pck", new / "loc")
    shutil.rmtree(target, ignore_errors=True)
    new.rename(target)
    print(f"took what is needed from {game} ({count} text tables)", flush=True)


if __name__ == "__main__":
    build(*sys.argv[1:2])
