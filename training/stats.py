"""What a model likes and where it loses: cards, relics, bosses, elites. Lets a model play numbered runs and counts them.

    python training/stats.py play coach-0.3.4 --model DIR     DIR holds model.bin, as export_model.py writes it
    python training/stats.py show coach-0.3.4                 shows the counts again
    python training/stats.py show coach-0.3.4 newer           two models side by side; * marks differences that are hardly luck
    python training/stats.py play try --model DIR --take ASTRAL_PULSE,THE_SMITH
    python training/stats.py taken try                        does the model win more or less when it has to take these cards?
    python training/stats.py play try --model DIR --no-rest 0-100
    python training/stats.py norest try                       does the model win more or less when it must not heal at a rest site?
    python training/stats.py play try --model DIR --no-heal 1 plays as the experimental training does (designs.py train --no-heal): at that
                                                              share of the rest sites healing is not offered while there is something else
    python training/stats.py last coach-0.3.4                 the run's last fight: what sets the won ones apart from the lost ones
    python training/stats.py first coach-0.3.4                the boss before it, where the health for the last fight is kept or lost

Every model plays the same numbered runs at Ascension 10 and takes its favourite option, as in the tests and the mod. The runs are
kept in lab/stats/NAME. 480 runs take about 15 minutes with 10 game copies; --copies sets how many play at once.
The first use builds a game copy of its own in lab/SimHostStats, so the ones used for training stay as they are.

With --take, a coin decides at every offer of these cards whether the model has to take the card or chooses freely. Both cases
happen in the same kind of runs, so the difference in wins afterwards is what the card did to this model. A model that never
learned to play a card may play it badly, so a loss does not prove the card weak.

With --no-rest, a coin decides at every rest site where the model could heal or do something else (upgrade a card, or what a relic
adds there), and where its health is in the named range (per cent of the most), whether it must not heal or chooses freely.
When it must not heal, it takes the other option it likes best. The model plays as it learned to, with healing to count on,
so a loss here does not prove that a model trained to heal less would be weaker.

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

import numpy as np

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
            process = subprocess.Popen([DOTNET, str(dll), "history", str(model), str(args.ascension), str(first), "1e9", str(out), "favourite", f"runs={share}",
                                        *([f"take={args.take}", f"share={args.share}"] if args.take else []),
                                        *([f"norest={args.no_rest[0] / 100}-{args.no_rest[1] / 100}", f"share={args.share}"] if args.no_rest else []),
                                        *([f"noheal={args.no_heal}"] if args.no_heal else [])],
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
    (folder / "about.json").write_text(json.dumps(dict(runs=done, ascension=args.ascension, first=args.first, take=args.take, no_rest=args.no_rest, no_heal=args.no_heal or None, share=args.share if args.take or args.no_rest else None, played=time.strftime("%Y-%m-%d %H:%M"),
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
    if any("offers" in r or "rests" in r or r.get("no_heal_floors") for n in names for r in load(n)):
        print("NOTE: some of these runs were played with --take, --no-rest or --no-heal, which make the model choose what it would not.")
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


def taken(names, draws=2000):
    """Runs won after the model had to take a card, against runs won after it chose freely, for every named card and all together."""
    runs = [r for n in names for r in load(n) if "offers" in r]
    if not runs:
        raise SystemExit("These runs were played without --take.")
    offers = [(at, act, card, forced, wanted != card, r["win"]) for at, r in enumerate(runs) for act, _, card, forced, wanted, _ in r["offers"]]
    run, act, card, forced, other, won = (np.array(x) for x in zip(*offers))
    # Later offers come only in runs that got that far. Comparing with the same act's average takes that out and leaves less luck.
    level = np.zeros(len(won))
    for a in np.unique(act):
        level[act == a] = won[act == a].mean()
    rest, dice = won - level, np.random.default_rng(1)
    # How far luck reaches: the same runs drawn again and again. Whole runs, because the offers in one run share its end.
    weight = np.array([np.bincount(dice.integers(0, len(runs), len(runs)), minlength=len(runs)) for _ in range(draws)])
    used = Counter(), Counter()
    for r in runs:
        for c, (played, left) in r["used"].items():
            used[0][c] += played
            used[1][c] += left

    def line(name, rows):
        yes, no = np.flatnonzero(rows & forced), np.flatnonzero(rows & ~forced)
        if len(yes) < 2 or len(no) < 2:
            return
        effect = rest[yes].mean() - rest[no].mean()
        a, b = weight[:, run[yes]], weight[:, run[no]]
        drawn = a @ rest[yes] / np.maximum(1, a.sum(1)) - b @ rest[no] / np.maximum(1, b.sum(1))
        low, high = np.percentile(drawn, [2.5, 97.5])
        cards = [name] if name in used[0] or name in used[1] else [] if name.isupper() else sorted(set(card[rows]))
        played, left = (sum(u[c] for c in cards) for u in used)
        print(f"   {name:<24} {len(yes):>5} {len(no):>5}   {won[yes].mean():6.1%} {won[no].mean():6.1%}   {effect * 100:+5.1f} ({low * 100:+5.1f} to {high * 100:+5.1f}) {'*' if low * high > 0 else ' '}"
              f"   {1 - other[rows].mean():5.1%}   {f'{played / (played + left):.0%} of {played + left}' if played + left else '-'}")

    print(f"{', '.join(names)}: {len(runs)} runs, {np.mean([r['win'] for r in runs]):.1%} won, {len(offers) / len(runs):.1f} offers of the named cards per run")
    print("Change: percentage points of runs won for each card the model had to take, and where the true change probably lies. *: hardly luck, looked at alone.")
    print("Played: when it could still play the card and ended the turn or played it, how often it played it.\n")
    print(f"   {'':<24} {'taken':>5} {'free':>5}   {'won':>6} {'won':>6}   change in points             wanted  played")
    line("all together", np.ones(len(won), bool))
    for a in (1, 2, 3):
        line(f"offered in act {a}", act == a)
    for c in sorted(set(card), key=lambda c: -(card == c).sum()):
        line(c, card == c)


def last(names):
    """Act 3 ends with two bosses in a row. What sets the won second fights apart from the lost ones: the model's state on arrival, or nothing that shows?"""
    runs = [r for n in names for r in load(n)]
    rows = []
    for r in runs:
        act3 = r["map_point_history"][2] if r.get("at_second_boss") and len(r["map_point_history"]) > 2 else []
        if len(act3) < 3 or act3[-2]["map_point_type"] != "boss":
            continue
        before, first, _ = (p["player_stats"][0] for p in act3[-3:])
        deck, earlier = r["final_deck"], [p["player_stats"][0] for act in r["map_point_history"] for p in act][:-2]
        rows.append({"won": r["win"], "first": short(act3[-2]["rooms"][-1]["model_id"]).removesuffix("_BOSS"), "second": short(act3[-1]["rooms"][-1]["model_id"]).removesuffix("_BOSS"),
                     "health before the first boss": before["current_hp"], "health lost in the first boss fight": before["current_hp"] - first["current_hp"], "health on arrival": first["current_hp"],
                     "most health": first["max_hp"], "potions used in the first boss fight": len(first.get("potion_used") or []),
                     "potions used before the two bosses": sum(len(p.get("potion_used") or []) for p in earlier), "cards in the deck": len(deck),
                     "upgraded cards": sum(c.endswith("+") for c in deck), "starter Strikes and Defends": sum(c.rstrip("+").startswith(("STRIKE_", "DEFEND_")) for c in deck),
                     "relics": len(r["final_relics"]), "owned": {"card " + c.rstrip("+") for c in deck} | {"relic " + x for x in r["final_relics"]}})
    won, lost = [x for x in rows if x["won"]], [x for x in rows if not x["won"]]
    if not any(r.get("at_second_boss") for r in runs):
        raise SystemExit("None of these runs came to a second boss in act 3: they were played at an ascension without one, or none got that far.")
    if not won or not lost:
        raise SystemExit(f"{len(rows)} of {len(runs)} runs reached the last fight, {len(won)} won it: too few to compare.")
    print(f"{', '.join(names)}: {len(runs)} runs, {np.mean([r['win'] for r in runs]):.1%} won. {len(rows)} reached the last fight, the second boss of act 3, and won it in {share([len(rows), len(won)]).strip()}.")
    print(f"With every last fight won, {len(rows) / len(runs):.1%} of the runs would be won.")
    if any("offers" in r or "rests" in r or r.get("no_heal_floors") for r in runs):
        print("NOTE: some of these runs were played with --take, --no-rest or --no-heal, which make the model choose what it would not.")
    print("In brackets: where the true share probably lies. *: hardly luck (more than three standard errors apart, with at least ten fights won and ten lost).")
    print(f"\n## On arrival at the last fight\n   {'average':<38} {'won':>7} {'lost':>7}")
    for key in [k for k in rows[0] if k not in ("won", "first", "second", "owned")]:
        a, b = (np.array([x[key] for x in part], float) for part in (won, lost))
        error = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) if min(len(a), len(b)) > 1 else 0
        print(f"   {key:<38} {a.mean():7.1f} {b.mean():7.1f}  {'*' if min(len(a), len(b)) >= 10 and error and abs(a.mean() - b.mean()) > 3 * error else ''}")
    tables = [("Last fight won, by health on arrival", lambda x: next(f"{lo:>3} to {hi}" for lo, hi in ((0, 19), (20, 34), (35, 49), (50, 64), (65, math.inf)) if x["health on arrival"] <= hi).replace("to inf", "or more")),
              ("Last fight won, by its boss", lambda x: x["second"]), ("Last fight won, by the boss before it", lambda x: x["first"])]
    for title, group in tables:
        print(f"\n## {title}")
        for k in sorted({group(x) for x in rows}):
            part = [x for x in rows if group(x) == k]
            print(f"   {k:<34} {share([len(part), sum(x['won'] for x in part)])} of {len(part):<5} arriving with {np.mean([x['health on arrival'] for x in part]):3.0f} health")
    print("\n## Cards and relics whose owners win the last fight more or less often than the others (at least 30 runs each way)")
    print("   What goes together, not what causes what: a card may be taken more in runs that already go well.")
    found = []
    for thing in sorted({t for x in rows for t in x["owned"]}):
        a, b = ([sum((thing in x["owned"]) == owns for x in rows), sum(x["won"] for x in rows if (thing in x["owned"]) == owns)] for owns in (True, False))
        if min(a[0], b[0]) >= 30 and apart(a, b):
            found.append((a[1] / a[0] - b[1] / b[0], thing, a, b))
    for _, thing, a, b in sorted(found, reverse=True):
        print(f"   {thing:<34} with it {share(a)} of {a[0]:<4}  without {share(b)} of {b[0]}")
    if not found:
        print("   none")


def norest(names, draws=2000):
    """Runs won after the model was not allowed to heal at a rest site, against runs won after it chose freely there."""
    runs = [r for n in names for r in load(n) if "rests" in r]
    if not runs:
        raise SystemExit("These runs were played without --no-rest.")
    rests, twice = [], 0
    for at, r in enumerate(runs):
        done = [p["player_stats"][0].get("rest_site_choices") or [] for act in r["map_point_history"] for p in act]  # by floor, from 1
        for act, floor, health, forced, wanted, took, other, _ in r["rests"]:
            # With a relic that allows two choices at a rest site, the model heals after all: the coin decides nothing there.
            if floor <= len(done) and done[floor - 1] == [took]:
                rests.append((at, act, round(health * 1000), forced, wanted, took, other, r["win"]))
            else:
                twice += 1
    if not rests:
        raise SystemExit("No rest site in these runs had the model's health in the named range.")
    run, act, health, forced, wanted, took, other, won = (np.array(x) for x in zip(*rests))
    # Later rest sites come only in runs that got that far. Comparing with the same act's average takes that out and leaves less luck.
    level = np.zeros(len(won))
    for a in np.unique(act):
        level[act == a] = won[act == a].mean()
    above, dice = won - level, np.random.default_rng(1)
    # How far luck reaches: the same runs drawn again and again. Whole runs, because the rest sites of one run share its end.
    weight = np.array([np.bincount(dice.integers(0, len(runs), len(runs)), minlength=len(runs)) for _ in range(draws)])

    def line(name, rows):
        yes, no = np.flatnonzero(rows & forced), np.flatnonzero(rows & ~forced)
        if len(yes) < 2 or len(no) < 2:
            return
        effect = above[yes].mean() - above[no].mean()
        a, b = weight[:, run[yes]], weight[:, run[no]]
        drawn = a @ above[yes] / np.maximum(1, a.sum(1)) - b @ above[no] / np.maximum(1, b.sum(1))
        low, high = np.percentile(drawn, [2.5, 97.5])
        print(f"   {name:<40} {len(yes):>8} {len(no):>6}   {won[yes].mean():6.1%} {won[no].mean():6.1%}   {effect * 100:+5.1f} ({low * 100:+5.1f} to {high * 100:+5.1f}) {'*' if low * high > 0 else ' '}")

    heal = wanted == "HEAL"
    print(f"{', '.join(names)}: {len(runs)} runs, {np.mean([r['win'] for r in runs]):.1%} won, {len(rests) / len(runs):.1f} rest sites with a coin per run; the model wanted to heal at {heal.mean():.1%} of them")
    print(f"Left out: {twice} rest sites where a relic allowed a second choice. Instead of healing it took: " + (", ".join(f"{k} {v}" for k, v in Counter(took[forced & heal]).most_common()) or "-"))
    print("Change: percentage points of runs won for each rest site where the model must not heal, and where the true change probably lies. *: hardly luck, looked at alone.")
    print("Half of all these rest sites went without healing, so this is what one more of them does in such runs, not what never healing would do.")
    print("The model plays as it learned to, with healing to count on: a model trained to heal less could fare better than this shows.")
    print("Where the model did not want to heal anyway, the coin changes nothing, so that row should show no change: it is a check on the method.\n")
    print(f"   {'':<40} {'no heal':>8} {'free':>6}   {'won':>6} {'won':>6}   change in points")
    line("all together", np.ones(len(won), bool))
    line("where it wanted to heal", heal)
    line("where it wanted something else", ~heal)
    for a in (1, 2, 3):
        line(f"wanted to heal, act {a}", heal & (act == a))
    for lo in range(0, 101, 10):
        line(f"wanted to heal, health {lo}{f' to {lo + 9}' if lo < 100 else ''}%", heal & (health // 100 == lo // 10))
    for what in sorted(set(other[heal])):
        line(f"wanted to heal, next best {what}", heal & (other == what))


def band(value, edges):
    """'  0 to 19', ' 20 to 34', ... ' 65 or more': the numbers are right-aligned so that the labels sort by size."""
    low = max(e for e in edges if e <= value)
    above = [e for e in edges if e > low]
    return f"{low:>3} to {above[0] - 1}" if above else f"{low:>3} or more"


def first(names):
    """The first of act 3's two bosses. The health left after it decides the last fight, so: which fights cost the most health,
    by boss, by the fight's length, by the health before it and by what the deck holds."""
    runs, rows = [], []
    for n in names:
        part = load(n)
        if any(r.get("at_second_boss") for r in part):
            runs += part
        else:
            print(f"NOTE: {n} is left out: none of its runs came to a second boss in act 3.")
    if not runs:
        raise SystemExit("None of these runs came to a second boss in act 3: they were played at an ascension without one, or none got that far.")
    for r in runs:
        act3 = r["map_point_history"][2] if len(r["map_point_history"]) > 2 else []
        # The fight is the last point but one if the run went on to the second boss, and the last point if the run ended in it.
        at = len(act3) - 2 if r.get("at_second_boss") else len(act3) - 1 if (r["last_act"], r["last_type"], r["win"]) == (3, "Boss", False) else 0
        if at < 1 or act3[at]["map_point_type"] != "boss":
            continue
        before, me, deck, died = act3[at - 1]["player_stats"][0], act3[at]["player_stats"][0], r["final_deck"], not r.get("at_second_boss")
        left = 0 if died else me["current_hp"]
        rows.append({"boss": short(act3[at]["rooms"][-1]["model_id"]).removesuffix("_BOSS"), "died": died, "lost": before["current_hp"] - left, "turns": act3[at]["rooms"][-1].get("turns_taken", 0),
                     "before": before["current_hp"], "left": left, "won": r["win"], "cards": len(deck), "upgraded": sum(c.endswith("+") for c in deck),
                     "starters": sum(c.rstrip("+").startswith(("STRIKE_", "DEFEND_")) for c in deck), "relics": len(r["final_relics"]),
                     "owned": {"card " + c.rstrip("+") for c in deck} | {"relic " + x for x in r["final_relics"]}})
    for x in rows:
        x["hurt"] = x["died"] or x["left"] < 50
    dead, low, well = [x for x in rows if x["died"]], [x for x in rows if not x["died"] and x["hurt"]], [x for x in rows if not x["hurt"]]
    print(f"{', '.join(names)}: {len(runs)} runs. {len(rows)} reached the first of act 3's two bosses: {len(dead)} died in that fight, "
          f"{len(low)} came out of it with under 50 health, {len(well)} with 50 or more.")
    print(f"The last fight was then won by {share([len(low), sum(x['won'] for x in low)]).strip()} of those under 50, and by {share([len(well), sum(x['won'] for x in well)]).strip()} of those with 50 or more.")
    if any("offers" in r or "rests" in r or r.get("no_heal_floors") for r in runs):
        print("NOTE: some of these runs were played with --take, --no-rest or --no-heal, which make the model choose what it would not.")
    print("Health lost: from the start of the fight to its end, healing in the fight counted in; all of it for a run that died there.")
    print("Hurt: died in this fight or left it with under 50 health. In brackets: where the true share probably lies. Turns: of the fights survived.")

    def table(title, group):
        print(f"\n## {title}\n   {'':<22} {'fights':>6} {'health lost':>12} {'turns':>6}   hurt")
        for k in sorted({group(x) for x in rows} - {None}):
            part = [x for x in rows if group(x) == k]
            turns = [x["turns"] for x in part if not x["died"]]
            print(f"   {k:<22} {len(part):>6} {np.mean([x['lost'] for x in part]):>12.1f} {f'{np.mean(turns):.1f}' if turns else '-':>6}   {share([len(part), sum(x['hurt'] for x in part)])}")

    table("By boss", lambda x: x["boss"])
    table("By how many turns the fight took (fights survived)", lambda x: None if x["died"] else band(x["turns"], (0, 7, 9, 11, 13, 16)))
    table("By health before the fight", lambda x: band(x["before"], (0, 50, 65, 80, 95)))
    table("By cards in the deck", lambda x: band(x["cards"], (0, 25, 29, 33, 37)))
    table("By upgraded cards", lambda x: band(x["upgraded"], (0, 6, 9, 12, 15)))
    table("By starter Strikes and Defends left", lambda x: band(x["starters"], (0, 3, 5, 7)))
    table("By relics", lambda x: band(x["relics"], (0, 14, 17, 20, 23)))
    print("\n## Cards and relics whose owners lose more or less health in this fight than the others (at least 30 fights each way, more than three standard errors apart)")
    print("   What goes together, not what causes what.")
    found = []
    for thing in sorted({t for x in rows for t in x["owned"]}):
        a, b = (np.array([x["lost"] for x in rows if (thing in x["owned"]) == owns], float) for owns in (True, False))
        if min(len(a), len(b)) >= 30 and abs(a.mean() - b.mean()) > 3 * math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) > 0:
            found.append((a.mean() - b.mean(), thing, a, b))
    for _, thing, a, b in sorted(found):
        print(f"   {thing:<34} with it {a.mean():5.1f} health lost in {len(a):<4}  without {b.mean():5.1f} in {len(b)}")
    if not found:
        print("   none")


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
    q.add_argument("--take", help="cards the model sometimes has to take when they are offered, such as ASTRAL_PULSE,THE_SMITH")
    q.add_argument("--share", type=float, default=0.5, help="in what share of the offers, or of the rest sites, the coin decides against the model")
    q.add_argument("--no-rest", type=lambda x: tuple(int(v) for v in x.split("-")), help="health range, in per cent of the most, in which the model sometimes must not heal at a rest site, such as 0-100")
    q.add_argument("--no-heal", type=float, default=0.0, help="the share of rest sites where healing is not offered while there is something else to do, as in designs.py train --no-heal")
    q = sub.add_parser("taken", help="what taking the named cards did (runs played with --take)")
    q.add_argument("names", nargs="+", help="several are counted together")
    q = sub.add_parser("norest", help="what not being allowed to heal at a rest site did (runs played with --no-rest)")
    q.add_argument("names", nargs="+", help="several are counted together")
    q = sub.add_parser("last", help="the run's last fight: what sets the won ones apart from the lost ones")
    q.add_argument("names", nargs="+", help="several are counted together")
    q = sub.add_parser("first", help="the boss before the last fight: which fights cost the most health")
    q.add_argument("names", nargs="+", help="several are counted together")
    q = sub.add_parser("show", help="show the counts of one model, or of two side by side")
    q.add_argument("names", nargs="+")
    q.add_argument("--all", action="store_true", help="every row instead of the top and bottom ones")
    args = p.parse_args()
    if args.what == "play":
        if args.no_rest and (args.take or len(args.no_rest) != 2 or not 0 <= args.no_rest[0] < args.no_rest[1] <= 100):
            p.error("--no-rest takes a range in per cent such as 0-100, and not together with --take")
        if not 0 <= args.no_heal <= 1 or args.no_heal and (args.take or args.no_rest):
            p.error("--no-heal takes a share from 0 to 1, and not together with --take or --no-rest")
        play(args)
        taken([args.name]) if args.take else norest([args.name]) if args.no_rest else show([args.name])
    elif args.what == "taken":
        taken(args.names)
    elif args.what == "norest":
        norest(args.names)
    elif args.what == "last":
        last(args.names)
    elif args.what == "first":
        first(args.names)
    elif len(args.names) > 2:
        p.error("show takes one or two names")
    else:
        show(args.names, args.all)


if __name__ == "__main__":
    main()
