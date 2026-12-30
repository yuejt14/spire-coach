"""Carries a saved training over to a new version of the game, whose cards, relics, monsters, powers, potions or events changed.

Everything the model knows is numbered alphabetically (src/SimHost/Vocabulary.cs), so one new card moves the rows of the tables
that come after it, and train.py refuses to go on ("The game's cards, monsters or events changed"). This writes a new save:
- every row of the tables (cards, marks, powers, monsters, relics, words) goes to its name's new place; all other weights stay as they are;
- a new name starts from the average of its kind (cards: normal or upgraded; potions; event choices; bosses; ...);
- the same moves are made in the averaged model ("steady") and in the optimizer's memory; new rows start with none;
- info and rules become those of the new game. The old save is only read.

    python training/carry_over.py regent --to regent-v2                        asks one game copy of the new game what it has
    python training/carry_over.py regent --to regent-v2 --info new_info.json   or reads it from a file
    python training/carry_over.py regent --to regent-v2 --same OLD_NAME=NEW_NAME   a name that was only renamed keeps its row
    python training/carry_over.py regent --to regent-v2 --dry-run              only says what would be kept, added and removed

It stops when the game changed in anything else the model is built from (sizes of what it reads, kinds of options),
because then the weights no longer fit. Afterwards start the training as usual under the new name."""
import argparse
import copy
import json
import shutil
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from model import RunNet  # noqa: E402

LAB = Path(__file__).resolve().parent.parent / "lab"
LISTS = ("cards", "marks", "powers", "monsters", "relics", "potions", "words")
TABLES = ("cards", "marks", "powers", "monsters", "relics", "words")  # the embedding tables, as named in RunNet
FOLLOWS = ("cardRows", "weights")  # numbers that follow from the lists


def rows(info, table):
    """A key for every row of a table: (kind, name). The card table holds each card twice (normal, upgraded), then the potions."""
    if table == "cards":
        keys = [(("card", up), name) for name in info["cards"] for up in (0, 1)] + [(("potion",), name) for name in info["potions"]]
        if len(keys) != info["cardRows"]:
            raise SystemExit(f"cardRows is {info['cardRows']}, but {len(info['cards'])} cards and {len(info['potions'])} potions make {len(keys)}.")
        return keys
    return [((kind(table, name),), name) for name in info[table]]


def kind(table, name):
    """What a new entry is like, to start it from the average of those."""
    if table != "words":
        return table
    for prefix in ("Event ", "BOSS ", "PATH "):
        if name.startswith(prefix):
            return prefix.strip()
    return "option" if ".options." in name else "other"


def list_of(table, k):
    """Which list a row of a table belongs to: the card table holds the cards and the potions."""
    return ("cards" if k[0] == "card" else "potions") if table == "cards" else table


def plan(old, new, same):
    """For every table, which old row each new row comes from (or None), and what was added and removed.
    A rename counts only in the lists where its old name is gone and its new name is new: the same name can be in several lists."""
    report = {}
    for name in LISTS:
        a, b = set(old[name]), set(new[name])
        report[name] = dict(kept=len(a & b), added=sorted(b - a), removed=sorted(a - b))
    renamed = {name: {} for name in LISTS}  # list -> new name -> old name
    for o, n in same.items():
        lists = [k for k in LISTS if o in report[k]["removed"] and n in report[k]["added"]]
        if not lists:
            raise SystemExit(f"--same {o}={n}: {o} must be gone and {n} new in the same list.")
        for k in lists:
            renamed[k][n] = o
    moves = {}
    for table in TABLES:
        old_rows, new_rows = rows(old, table), rows(new, table)
        where = {key: i for i, key in enumerate(old_rows)}
        source = [where.get((k, renamed[list_of(table, k)].get(name, name))) for k, name in new_rows]
        moves[table] = (old_rows, new_rows, source)
    return moves, report


def differences(info, new_info):
    """What changed besides the lists; any of it means the weights no longer fit."""
    keys = sorted(k for k in set(info) | set(new_info) if k not in LISTS and k not in FOLLOWS and info.get(k) != new_info.get(k))
    return ", ".join(f"{k} {info.get(k)} -> {new_info.get(k)}" for k in keys)


def move_table(weight, old_rows, new_rows, source):
    """The new table: kept rows copied, new rows the average of their kind (without the unknown row 0)."""
    out = weight.new_empty((len(new_rows), weight.shape[1]))
    for i, ((k, name), j) in enumerate(zip(new_rows, source)):
        if j is not None:
            out[i] = weight[j]
        else:
            like = [r for r, (kk, nn) in enumerate(old_rows) if kk == k and nn != "?"] or [r for r, (_, nn) in enumerate(old_rows) if nn != "?"]
            out[i] = weight[like].mean(0)
    return out


def move_state(state, moves):
    """A model's weights with every table moved."""
    out = dict(state)
    for table, (old_rows, new_rows, source) in moves.items():
        out[f"{table}.weight"] = move_table(state[f"{table}.weight"], old_rows, new_rows, source)
    return out


def _zeros_for_new(weight, new_rows, source):
    out = weight.new_zeros((len(new_rows), weight.shape[1]))
    for i, j in enumerate(source):
        if j is not None:
            out[i] = weight[j]
    return out


def move_optimizer(opt_state, net, moves):
    """Adam keeps two numbers per weight, in the order of net.parameters(). Kept rows keep them, new rows start at zero."""
    out = copy.deepcopy(opt_state)
    index = {name: i for i, (name, _) in enumerate(net.named_parameters())}
    for table, (_, new_rows, source) in moves.items():
        i = index[f"{table}.weight"]
        if i not in out["state"]:
            continue
        for k in ("exp_avg", "exp_avg_sq"):
            out["state"][i][k] = _zeros_for_new(out["state"][i][k], new_rows, source)
    return out


def new_game_info():
    """What the new game has, from one game copy (the files in lab/game and lab/SimHostRun now)."""
    from worker import Worker
    w = Worker(0, "carry-")
    try:
        return w.info
    finally:
        w.process.kill()


def carry(old, new_info, rules, same):
    """The new save, built in memory from the old one."""
    info = old["info"]
    if different := differences(info, new_info):
        raise SystemExit("The game changed in more than its lists, so the weights no longer fit: " + different)
    moves, report = plan(info, new_info, same)
    net = RunNet(new_info)
    saved = dict(old)
    saved["net"] = move_state(old["net"], moves)
    saved["steady"] = move_state(old.get("steady", old["net"]), moves)
    saved["opt"] = move_optimizer(old["opt"], net, moves)
    net.load_state_dict(saved["net"])  # every shape must fit the new game
    saved["info"], saved["rules"] = new_info, rules
    saved["carried"] = dict(at=time.strftime("%Y-%m-%d %H:%M"), rules_before=old.get("rules"), renamed=same,
                            **{k: dict(added=len(v["added"]), removed=len(v["removed"])) for k, v in report.items()})
    return saved, report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="the training to carry over, for example regent")
    p.add_argument("--to", required=True, help="the name of the new training (or a folder, for tests); it must not exist yet")
    p.add_argument("--info", type=Path, help="the new game's info as JSON, instead of asking a game copy")
    p.add_argument("--rules", help="the new game's fingerprint (by default worked out from lab/game and lab/SimHostRun)")
    p.add_argument("--same", action="append", default=[], metavar="OLD=NEW", help="a name that was only renamed; may be given several times")
    p.add_argument("--dry-run", action="store_true", help="only say what would be kept, added and removed")
    p.add_argument("--save", type=Path, help="carry this save file instead of the run's latest.pt (for tests)")
    args = p.parse_args()

    same = dict(s.split("=", 1) for s in args.same)
    source = args.save or LAB / "runs" / args.run / "latest.pt"
    target = Path(args.to) if "/" in args.to else LAB / "runs" / args.to
    if target.exists() and not args.dry_run:
        raise SystemExit(f"{target} exists already; choose another name.")
    old = torch.load(source, map_location="cpu", weights_only=True)
    new_info = json.loads(args.info.read_text()) if args.info else new_game_info()
    if args.rules:
        rules = args.rules
    else:
        from hub import fingerprint
        rules = fingerprint(LAB, "inside")
    if not args.dry_run:
        saved, report = carry(old, new_info, rules, same)
    else:
        _, report = plan(old["info"], new_info, same)
    for name, r in report.items():
        line = f"{name:9} kept {r['kept']}, added {len(r['added'])}, removed {len(r['removed'])}"
        print(line)
        for word, names in (("added", r["added"]), ("removed", r["removed"])):
            if names:
                print(f"   {word}: " + ", ".join(names[:30]) + (f" and {len(names) - 30} more" if len(names) > 30 else ""))
    if args.dry_run:
        if different := differences(old["info"], new_info):
            print("It could not be carried over: the game changed in more than its lists, so the weights no longer fit: " + different)
        print("Nothing written (--dry-run).")
        return
    target.mkdir(parents=True)
    torch.save(saved, target / "latest.pt")
    for history in ("log.jsonl", "tests.jsonl"):  # the curves go on; old lesson files do not, their numbers are the old ones
        if (source.parent / history).exists():
            shutil.copy2(source.parent / history, target / history)
    print(f"wrote {target / 'latest.pt'}, rules {rules}; {source} is unchanged. Start the training under the name {args.to}.")


if __name__ == "__main__":
    main()
