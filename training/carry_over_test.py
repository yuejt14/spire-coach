"""Checks carry_over.py on a copy of a save: the lists are shuffled, made-up names added, some real ones removed and one renamed.
Then the carried model must make exactly the same decisions as before on real games from the run's lesson files.

    python training/carry_over_test.py regent

It works on a copy of the save in memory and writes nothing into lab/runs."""
import copy
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from carry_over import LAB, LISTS, carry, rows  # noqa: E402
from model import RunNet  # noqa: E402
from train import Data  # noqa: E402

# Which lesson arrays hold numbers of which table.
INDEXES = {"card_ids": "cards", "pile_cards": "cards", "card_marks": "marks", "pile_marks": "marks", "enemy_ids": "monsters",
           "relic_ids": "relics", "option_relics": "relics", "power_ids": "powers", "words": "words", "option_words": "words"}
SAMPLE = 1 << 30  # every decision of the lesson file, the same ones "in use" was taken from


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else "regent"
    folder = LAB / "runs" / run
    old = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
    old = copy.deepcopy(old)  # a copy: nothing below touches the file
    info = old["info"]
    # Lesson files keep small numbers; the training reads them wider.
    lesson = {k: v.astype(np.int32) if v.dtype == np.int16 else v.astype(np.float32) if v.dtype == np.float16 else v
              for k, v in np.load(sorted((folder / "lessons").glob("games_*.npz"))[-1]).items()}

    # Which entries the sample uses, so that only unused ones are removed.
    used = {t: set() for t in ("cards", "marks", "powers", "monsters", "relics", "words")}
    for k, t in INDEXES.items():
        used[t] |= set(np.unique(lesson[k]).tolist())

    rng = random.Random(7)
    new = copy.deepcopy(info)
    removed, renamed = {}, {}
    for name in LISTS:
        table = "cards" if name in ("cards", "potions") else name
        keys = rows(info, table)
        if name == "cards":
            in_use = {keys[i][1] for i in used["cards"] if keys[i][0][0] == "card"}
        elif name == "potions":
            in_use = {keys[i][1] for i in used["cards"] if keys[i][0] == ("potion",)}
        else:
            in_use = {keys[i][1] for i in used[name]}
        unused = [n for n in info[name][1:] if n not in in_use]
        gone = rng.sample(unused, min(2, len(unused)))
        removed[name] = gone
        names = [n for n in info[name][1:] if n not in gone]
        # One name in use is renamed (cards and relics), so its row must follow the new name.
        if name == "relics":
            was = sorted(n for n in names if n in in_use)[0]
            names = [f"RENAMED_{was}" if n == was else n for n in names]
            renamed[was] = f"RENAMED_{was}"
        if name == "cards":
            # Renamed to a name that a relic in use has already: the relic must keep its own row.
            was = sorted(n for n in names if n in in_use)[0]
            taken = sorted(rows(info, "relics")[i][1] for i in used["relics"] if rows(info, "relics")[i][1] not in info["cards"] and i > 1)[0]
            names = [taken if n == was else n for n in names]
            renamed[was] = taken
            print(f"card {was} renamed to {taken}, the name of a relic in use")
        names += [f"MADE_UP_{name.upper()}_{i}" for i in range(3)]
        rng.shuffle(names)
        new[name] = ["?"] + names  # 0 stays the unknown row, as in the game
    new["cardRows"] = 2 * len(new["cards"]) + len(new["potions"])
    new["weights"] = int(sum(p.numel() for p in RunNet(new).parameters()))

    saved, report = carry(old, new, "test-rules", renamed)
    for name in LISTS:
        r = report[name]
        print(f"{name:9} kept {r['kept']}, added {len(r['added'])}, removed {len(r['removed'])}")

    # The same games, with every number moved to the new place.
    def mapping(table):
        # A rename belongs to the list it was made in (the card's rename is not the relic's).
        keys_old, keys_new = rows(info, table), rows(new, table)
        where = {k: i for i, k in enumerate(keys_new)}
        def target(k, n):
            listed = ("cards" if k[0] == "card" else "potions") if table == "cards" else table
            return renamed.get(n, n) if n in info[listed] and renamed.get(n, n) in new[listed] and n not in new[listed] else n
        return np.array([where.get((k, target(k, n)), -1) for k, n in keys_old])

    moved = dict(lesson)
    for k, t in INDEXES.items():
        m = mapping(t)
        moved[k] = m[lesson[k].astype(np.int64)].astype(lesson[k].dtype)
        if (moved[k] < 0).any():
            raise SystemExit(f"the sample uses a removed entry in {k}")

    def scores(state, inf, parts):
        net = RunNet(inf)
        net.load_state_dict(state)
        net.eval()
        data = Data([parts], inf, "cpu")
        at = torch.arange(min(SAMPLE, data.n))
        b = data.take(at)
        with torch.no_grad():
            s, v, w = net(b)
        return s.masked_fill(b["option_mask"] == 0, 0), v, w, b["option_mask"]

    worst = 0.0
    for which in ("net", "steady"):
        s0, v0, w0, m0 = scores(old[which], info, lesson)
        s1, v1, w1, m1 = scores(saved[which], new, moved)
        same_choice = (s0.masked_fill(m0 == 0, -1e9).argmax(1) == s1.masked_fill(m1 == 0, -1e9).argmax(1)).float().mean().item()
        diff = max((s0 - s1).abs().max().item(), (v0 - v1).abs().max().item(), (w0 - w1).abs().max().item())
        worst = max(worst, diff)
        print(f"{which:6}: {len(s0)} decisions, same favourite {same_choice:.2%}, largest difference in scores, values, win chances {diff:.3g}")

    # The optimizer: kept rows keep their memory, new rows start empty, and it fits the new model.
    net = RunNet(new)
    opt = torch.optim.Adam(net.parameters())
    opt.load_state_dict(saved["opt"])
    index = {n: i for i, (n, _) in enumerate(net.named_parameters())}
    i = index["cards.weight"]
    keys_old, keys_new = rows(info, "cards"), rows(new, "cards")
    card = next(o for o in renamed if o in info["cards"] and o not in new["cards"])
    pick, was = keys_new.index((("card", 0), renamed[card])), keys_old.index((("card", 0), card))
    made_up = next(j for j, (k, n) in enumerate(keys_new) if n.startswith("MADE_UP_"))
    a_old, a_new = old["opt"]["state"][i]["exp_avg"], saved["opt"]["state"][i]["exp_avg"]
    optimizer_ok = torch.equal(a_old[was], a_new[pick]) and a_new[made_up].abs().sum().item() == 0
    print(f"optimizer: renamed row kept its memory and a new row starts at zero: {optimizer_ok}")
    print("PASSED" if worst == 0 and optimizer_ok else "FAILED")
    sys.exit(0 if worst == 0 and optimizer_ok else 1)


if __name__ == "__main__":
    main()
