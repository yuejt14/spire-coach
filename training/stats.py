"""What a model likes and where it loses: cards, relics, bosses, elites. Lets a model play numbered runs and counts them.

    python training/stats.py play coach-0.3.4 --model DIR     DIR holds model.bin, as export_model.py writes it
    python training/stats.py show coach-0.3.4                 shows the counts again
    python training/stats.py show coach-0.3.4 newer           two models side by side; * marks differences that are hardly luck

Every model plays the same numbered runs at Ascension 10 and takes its favourite option, as in the tests and the mod. The runs are
kept in lab/stats/NAME. 480 runs take about 15 minutes with 10 game copies; --copies sets how many play at once.
The first use builds a game copy of its own in lab/SimHostStats, so the ones used for training stay as they are.

"Taken" says what the model likes, not what is good: runs that go well also see more cards and relics."""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from worker import DOTNET, GAME, LAB, WINDOWS, tie  # noqa: E402

SOURCE, BUILD, KEPT = LAB.parent / "src" / "SimHost", LAB / "SimHostStats", LAB / "stats"
FIGHTS = ("monster", "elite", "boss")
STUCK = 300  # seconds without a finished run before a game copy is given up


def build():
    """Copies and builds the game side if its source is newer than the last build."""
    dll = BUILD / "out" / "SimHost.dll"
    files = [f for f in SOURCE.iterdir() if f.suffix in (".cs", ".csproj")]
    if dll.exists() and all(f.stat().st_mtime <= dll.stat().st_mtime for f in files):
        return dll
    print("building the game copy ...", flush=True)
    shutil.rmtree(BUILD / "source", ignore_errors=True)
    (BUILD / "source").mkdir(parents=True)
    for f in files:
        shutil.copy(f, BUILD / "source")
    done = subprocess.run([DOTNET, "build", str(BUILD / "source" / "SimHost.csproj"), "-c", "Release", "-o", str(BUILD / "out"), "--nologo", "-v", "q", f"-p:GameDir={LAB / 'game'}"],
                          capture_output=True, text=True)
    if done.returncode:
        raise SystemExit("The game copy could not be built:\n" + "\n".join(x for x in done.stdout.splitlines() if "error" in x)[:3000])
    os.utime(dll)
    return dll


def play(args):
    model, folder = args.model / "model.bin", KEPT / args.name
    if not model.exists():
        raise SystemExit(f"There is no model.bin in {args.model}. training/export_model.py writes one.")
    if folder.exists():
        raise SystemExit(f"{folder} already exists. Choose another name, or delete it first.")
    dll = build()
    folder.mkdir(parents=True)
    env = dict(os.environ, SIM_GAME_DIR=str(GAME), DOTNET_gcServer="0", DOTNET_TieredPGO="1")
    lower = dict(creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS) if WINDOWS else dict(preexec_fn=lambda: os.nice(5))
    copies, first = [], args.first
    copy_count = min(args.copies, args.runs)
    for copy in range(copy_count):
        share = args.runs // copy_count + (copy < args.runs % copy_count)
        out = folder / f"runs-{copy}.jsonl"
        with open(folder / f"copy-{copy}.log", "w") as log:
            process = subprocess.Popen([DOTNET, str(dll), "history", str(model), str(args.ascension), str(first), "1e9", str(out), "favourite", f"runs={share}"],
                                       stdout=log, stderr=subprocess.STDOUT, env=env, **lower)
        tie(process)
        copies.append([process, out, -1, time.time()])
        first += share
    start = told = time.time()
    try:
        while any(c[0].poll() is None for c in copies):
            time.sleep(1)
            for c in copies:
                size = c[1].stat().st_size if c[1].exists() else 0
                if size != c[2]:
                    c[2:] = size, time.time()
                elif c[0].poll() is None and time.time() - c[3] > STUCK:
                    print(f"{c[1].name}: no finished run for {STUCK} s, given up", flush=True)
                    c[0].kill()
            if time.time() - told > 60:
                told = time.time()
                print(f"{len(load(args.name))} of {args.runs} runs after {(told - start) / 60:.0f} min", flush=True)
    finally:
        for c in copies:
            if c[0].poll() is None:
                c[0].kill()
    done = len(load(args.name))
    about = args.model / "model.json"
    about = json.loads(about.read_text(encoding="utf-8")) if about.exists() else {}
    (folder / "about.json").write_text(json.dumps(dict(runs=done, ascension=args.ascension, first=args.first, played=time.strftime("%Y-%m-%d %H:%M"),
                                                       **{k: about.get(k) for k in ("run", "save", "decisions")}), indent=1), encoding="utf-8")
    if done < args.runs:
        print(f"NOTE: only {done} of {args.runs} runs were finished. See {folder / 'copy-*.log'}")


def load(name):
    folder = KEPT / name
    if not folder.exists():
        raise SystemExit(f"There are no runs in {folder}. Make them with: stats.py play {name} --model DIR")
    lines = (line for path in sorted(folder.glob("runs-*.jsonl")) for line in open(path, encoding="utf-8"))
    return [json.loads(line) for line in lines if line.endswith("\n")]  # the last line of a running copy may be half written


def short(x):
    return str(x["id"] if isinstance(x, dict) else x).split(".")[-1]


class Counts:
    """For every table: name -> [how often it could happen, how often it did]."""

    def __init__(self, name):
        self.name, runs = name, load(name)
        if not runs:
            raise SystemExit(f"{name} has no finished runs yet.")
        self.runs, self.tables, self.damage = len(runs), defaultdict(lambda: defaultdict(lambda: [0, 0])), defaultdict(int)
        self.regent = {a[0] for path in sorted((KEPT / name).glob("*.rarity"))[:1] for a in map(str.split, open(path, encoding="utf-8")) if a[-1] == "REGENT_CARD_POOL"}
        self.removed = Counter()
        for run in runs:
            self.count(run)
        late = [r for r in runs if r["last_act"] == 3]
        self.deck = sum(len(r["final_deck"]) for r in late) / max(1, len(late))
        self.late = len(late)
        for title, part in (("Cards in the deck, runs that reached act 3", "final_deck"), ("Relics owned, runs that reached act 3", "final_relics")):
            for r in late:
                for x in {x.rstrip("+") for x in r[part]}:
                    self.tables[title][x][1] += 1
            for row in self.tables[title].values():
                row[0] = len(late)

    def add(self, table, key, happened):
        row = self.tables[table][key]
        row[0] += 1
        row[1] += bool(happened)

    def count(self, run):
        won, history = run["win"], run["map_point_history"]
        self.add("Overall", "won", won)
        for act in (1, 2):
            self.add("Overall", f"past act {act}", run["last_act"] > act)
        if not won:
            for act in (1, 2, 3):
                for kind in ("Monster", "Elite", "Boss"):
                    self.add("Where lost runs end", f"act {act} {kind.lower()}", (run["last_act"], run["last_type"]) == (act, kind))
        for act, points in enumerate(history, 1):
            for at, point in enumerate(points):
                last = act == len(history) and at == len(points) - 1
                me, rooms = point["player_stats"][0], point.get("rooms") or []
                kinds = {r["room_type"] for r in rooms}
                self.fights(run, act, [r for r in rooms if r["room_type"] in FIGHTS], me["damage_taken"], last)
                cards = me.get("card_choices") or []
                if kinds & set(FIGHTS) and cards:
                    self.add("Overall", "card reward skipped", not any(c["was_picked"] for c in cards))
                    for c in cards:
                        self.add("Cards taken when offered after a fight", short(c["card"]), c["was_picked"])
                if "shop" in kinds:
                    # The record lists the cards left behind as choices, and the bought ones as gained.
                    for c in cards:
                        self.add("Cards bought when in the shop", short(c["card"]), False)
                    for c in me.get("cards_gained") or []:
                        self.add("Cards bought when in the shop", short(c), True)
                for c in me.get("ancient_choice") or []:
                    self.add(f"Relics chosen from the Ancient, act {act}", c["TextKey"], c["was_chosen"])
                for c in me.get("cards_removed") or []:
                    self.removed[short(c)] += 1

    def fights(self, run, act, fights, damage, last):
        for fight in fights:
            lost = last and not run["win"] and fight is fights[-1] and run["last_type"] in ("Monster", "Elite", "Boss")
            name, kind = short(fight["model_id"]), fight["room_type"]
            table = {"boss": "Bosses, share lost", "elite": "Elites, share lost", "monster": "Normal fights, share lost"}[kind]
            key = f"act {act} {name.removesuffix('_BOSS').removesuffix('_ELITE')}"
            self.add(table, key, lost)
            self.damage[table, key] += damage
            if kind == "boss" and act == 3:
                self.add("Act 3 has two bosses in a row, share lost", "second" if last and run["at_second_boss"] else "first", lost)


def share(row):
    """The share, and how far it may be off by luck (95%; Wilson's formula, which also works for 0 of 50)."""
    if not row[0]:
        return f"{'-':>18}"
    n, p, z = row[0], row[1] / row[0], 1.96
    middle, reach = (p + z * z / 2 / n) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return f"{p:6.1%} ({max(0, middle - reach):4.0%} -{min(1, middle + reach):4.0%})"


def apart(a, b):
    """Whether two shares differ by more than three standard errors. With hundreds of rows, two would mark many by luck."""
    if not a[0] or not b[0]:
        return False
    p = (a[1] + b[1]) / (a[0] + b[0])
    return abs(a[1] / a[0] - b[1] / b[0]) > 3 * math.sqrt(p * (1 - p) * (1 / a[0] + 1 / b[0])) > 0


# title, fewest chances to be shown, rows at the top, rows at the bottom (None: all), only Regent's own cards
TABLES = [("Overall", 1, None, 0, False), ("Where lost runs end", 1, None, 0, False), ("Bosses, share lost", 1, None, 0, False), ("Act 3 has two bosses in a row, share lost", 1, None, 0, False),
          ("Elites, share lost", 1, None, 0, False), ("Normal fights, share lost", 20, 8, 0, False), ("Cards taken when offered after a fight", 30, 25, 25, True), ("Cards bought when in the shop", 30, 15, 0, False),
          ("Cards in the deck, runs that reached act 3", 1, 25, 0, False), ("Relics owned, runs that reached act 3", 1, 20, 0, False)] + [(f"Relics chosen from the Ancient, act {a}", 20, None, 0, False) for a in (1, 2, 3)]


def show(names, everything=False):
    all_counts = [Counts(n) for n in names]
    a, b = all_counts[0], all_counts[-1]
    print(", ".join(f"{c.name}: {c.runs} runs, {c.late} reached act 3 with {c.deck:.0f} cards on average" for c in all_counts))
    print("In brackets: where the true share probably lies." + (" *: hardly luck (that large by chance in about 1 of 400 rows)." if a is not b else ""))
    for title, fewest, top, bottom, own in TABLES:
        rows = {k: r for k, r in a.tables[title].items() if r[0] >= fewest and (not own or not a.regent or k in a.regent)}
        if title.startswith(("Overall", "Where", "Act 3")):
            keys = list(rows)
        elif "share lost" in title:  # act by act, the hardest first
            keys = sorted(rows, key=lambda k: (title.startswith("Normal") or k[:5], -rows[k][1] / rows[k][0], -a.damage[title, k] / rows[k][0]))
        else:
            keys = sorted(rows, key=lambda k: (-rows[k][1] / rows[k][0], -rows[k][0], k))
        shown = keys if everything or top is None or len(keys) <= top + bottom else keys[:top] + ([None] + keys[-bottom:] if bottom else [])
        extra = [k for k in keys if k not in shown and a is not b and apart(a.tables[title][k], b.tables[title][k])]
        if not shown:
            continue
        print(f"\n## {title}")
        for k in shown + extra:
            if k is None:
                print("   ...")
                continue
            line = f"   {k:<34}"
            for c in all_counts:
                row = c.tables[title].get(k, [0, 0])
                hurt = f"  {c.damage[title, k] / row[0]:3.0f} damage" if row[0] and (title, k) in c.damage else ""
                line += f" {share(row)} of {row[0]:<5}{hurt}  "
            print((line + ("*" if a is not b and apart(a.tables[title][k], b.tables[title].get(k, [0, 0])) else "")).rstrip())
    for c in all_counts:
        print(f"\nCards removed most ({c.name}): " + ", ".join(f"{k} {v}" for k, v in c.removed.most_common(6)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    q = sub.add_parser("play", help="let a model play, then show its counts")
    q.add_argument("name", help="a name for these runs")
    q.add_argument("--model", type=Path, required=True, help="the folder with model.bin")
    q.add_argument("--runs", type=int, default=480)
    q.add_argument("--copies", type=int, default=max(1, (os.cpu_count() or 2) * 5 // 8), help="game copies that play at once")
    q.add_argument("--ascension", type=int, default=10)
    q.add_argument("--first", type=int, default=971_000_000, help="the number of the first run")
    q = sub.add_parser("show", help="show the counts of one model, or of two side by side")
    q.add_argument("names", nargs="+")
    q.add_argument("--all", action="store_true", help="every row instead of the top and bottom ones")
    args = p.parse_args()
    if args.what == "play":
        play(args)
        show([args.name])
    elif len(args.names) > 2:
        p.error("show takes one or two names")
    else:
        show(args.names, args.all)


if __name__ == "__main__":
    main()
