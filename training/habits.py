"""What a training's model tends to choose, measured on its own practice games, so that habits such as "never takes this
card" or "chooses more and more at random" show early. mac/selfplay.py asks the tested (averaged) model for its chances on
a round of games every ten minutes and writes the sums once an hour into the run's habits.jsonl; this program shows them.

    python training/habits.py selfplay-cards-ppo3              the last 6 hours next to the run's first 6
    python training/habits.py selfplay-cards-ppo3 --hours 12   another window
    python training/habits.py selfplay-cards-ppo3 --all        every row of every table

Chances, not counts of what was taken: a practice game draws its choices, so what it took says little about a card that is
offered thirty times an hour. "Randomness" is the entropy of the model's chances (0: always the same option). The games are
the practice games, one in five of them below Ascension 10; stats.py shows what a model does in the numbered test runs."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

FIGHT = ("EndTurn", "Play", "Pick", "StopPicking", "Potion")  # Decision.cs OptionKind
RUN = ("Path", "Event", "Rest", "Reward", "ChestRelic", "Card", "CardAlternative", "Buy", "PickCard", "StopPicking", "Bundle", "Relic", "Leave", "UsePotion",
       "DropPotion", "Dig")  # Choices.cs RunOptionKind
SIDE = ("CardAlternative", "StopPicking", "Leave", "UsePotion", "DropPotion")  # stand beside the options a decision is about
NAMES = {"Path": "path", "Event": "event", "Rest": "rest site", "Reward": "rewards after a fight", "ChestRelic": "chest", "Card": "card reward", "Buy": "shop",
         "PickCard": "cards from the deck", "Bundle": "card bundle", "Relic": "relic choice", "Dig": "dig", "DropPotion": "potion to give up",
         "UsePotion": "potion between fights", "Leave": "leave or stay", "CardAlternative": "instead of a card", "StopPicking": "enough picked"}
TABLES = ("Card", "Buy", "Rest", "Path", "Event", "Relic", "ChestRelic", "Reward", "Bundle")  # offered once: a chance per offer means something
WATCHED = ("Card", "Buy", "Relic", "Rest", "Event")  # where an option the model never takes is worth an alarm
OFTEN, HARDLY, FAR, ENOUGH = 200, 0.01, 0.2, 500  # offers for a verdict; "never taken"; randomness this far from the start; decisions for a verdict


def about(kinds, options, info):
    """What each decision is about: the kind most of its options have, leaving aside those that only stand beside the
    others (SIDE) unless it has no others. kinds: every option's kind, flat; options: how many options each decision has.
    With it, how many options of every kind each decision has."""
    n, fights = len(options), info["fightKinds"]
    if fights != len(FIGHT) or info["kinds"] != fights + len(RUN):
        raise ValueError("the game has other kinds of options than habits.py knows (Decision.cs, Choices.cs)")
    wide = fights + len(RUN)
    per = np.bincount(np.repeat(np.arange(n), options) * wide + np.asarray(kinds, np.int64), minlength=n * wide).reshape(n, wide)
    main = per.copy()
    main[:, [fights + RUN.index(k) for k in SIDE]] = 0
    return np.where(main.sum(1) > 0, main.argmax(1), per.argmax(1)), per


OPEN = {"cards": ("Card",), "shops": ("Buy",), "events": ("Event", "Relic")}  # --open-...: the kinds of decision each acts on


def open_weights(kinds, options, fight, info, weights):
    """For every decision the weight of keeping all its options' chances away from zero (selfplay.py --open-cards,
    --open-shops, --open-events): weights names them as OPEN does. A decision is of a kind exactly when the tracker
    counts it as that kind (about). Nothing in a fight has a weight."""
    code, _ = about(kinds, options, info)
    out = np.zeros(len(options), np.float32)
    for name, weight in weights.items():
        for kind in OPEN[name]:
            out[~np.asarray(fight, bool) & (code == info["fightKinds"] + RUN.index(kind))] = weight
    return out


class Tally:
    """Sums over the rounds of an hour. kinds: kind of decision -> [decisions, options, randomness, chance of the favourite,
    decisions with a favourite over 99%]; items: table -> item -> [offers, chances, times it was the favourite]."""

    def __init__(self):
        self.passes, self.kinds, self.items = 0, {}, {}

    def add(self, flat, counts, starts, fight, logs, info):
        """flat, counts, starts: a round as follow.Lessons holds it; fight: per decision; logs: the model's log-chances for
        every option of every decision, flat like the options (selfplay.chances)."""
        n, fights = len(counts), info["fightKinds"]
        kinds = flat["option_kinds"].astype(np.int64)
        code, per = about(kinds, counts[:, 5], info)  # what most of its options are
        if n == 0 or (counts[:, 5] < 1).any():
            return
        owner = np.repeat(np.arange(n), counts[:, 5])
        logs = logs.astype(np.float64)
        p = np.exp(logs)
        randomness, top = np.add.reduceat(-p * logs, starts[:, 5]), np.maximum.reduceat(p, starts[:, 5])
        choosing = per[:, FIGHT.index("Pick")] + per[:, FIGHT.index("StopPicking")] > 0
        for c in np.unique(code[~fight]):
            self._kind(NAMES.get(RUN[c - fights], RUN[c - fights]), ~fight & (code == c), counts, randomness, top)
        self._kind("fight", fight & ~choosing, counts, randomness, top)
        self._kind("fight, choosing cards", fight & choosing, counts, randomness, top)

        # What each option is: a relic, else the first card or potion it is about, else its word. An event's option is its
        # word: the cards it is linked to are only shown in its text. A card's number is twice its place in the list, plus
        # one if upgraded (Vocabulary.cs OfCard); the potions follow the cards.
        link = np.repeat(np.arange(n), counts[:, 7])
        thing = np.full(len(kinds), -1, np.int64)
        thing[(starts[link, 5] + flat["link_options"])[::-1]] = flat["card_ids"][starts[link, 0] + flat["link_cards"]][::-1]
        relics, words, cards = flat["option_relics"].astype(np.int64), flat["option_words"].astype(np.int64), len(info["cards"])
        favourite = p >= top[owner]
        for table in TABLES:
            for at in np.flatnonzero(kinds == fights + RUN.index(table)):
                if relics[at] > 0:
                    name = info["relics"][relics[at]]
                elif thing[at] >= 0 and not (table == "Event" and words[at] > 0):  # plain and upgraded cards are counted together
                    name = info["cards"][thing[at] // 2] if thing[at] < 2 * cards else "potion " + info["potions"][thing[at] - 2 * cards]
                else:
                    name = info["words"][words[at]]
                row = self.items.setdefault(table, {}).setdefault(name, [0, 0.0, 0])
                row[0] += 1
                row[1] += float(p[at])
                row[2] += int(favourite[at])
        self.passes += 1

    def _kind(self, name, rows, counts, randomness, top):
        if rows.any():
            row = self.kinds.setdefault(name, [0, 0, 0.0, 0.0, 0])
            for i, more in enumerate((rows.sum(), counts[rows, 5].sum(), randomness[rows].sum(), top[rows].sum(), (top[rows] > 0.99).sum())):
                row[i] += float(more) if i in (2, 3) else int(more)

    def line(self):
        return dict(passes=self.passes, kinds=self.kinds, items={t: {k: [v[0], round(v[1], 4), v[2]] for k, v in rows.items()} for t, rows in self.items.items()})


def together(lines):
    """Several hours as one."""
    kinds, items = {}, {}
    for line in lines:
        for name, row in line["kinds"].items():
            kinds[name] = [a + b for a, b in zip(kinds.get(name, [0] * 5), row)]
        for table, rows in line["items"].items():
            for name, row in rows.items():
                items.setdefault(table, {})[name] = [a + b for a, b in zip(items.get(table, {}).get(name, [0] * 3), row)]
    return kinds, items


def hardly(rows):
    """The items on offer often enough that the model all but never takes."""
    return sorted(k for k, v in rows.items() if v[0] >= OFTEN and v[1] / v[0] < HARDLY)


def show(run, hours, everything):
    path = Path(run) if Path(run).exists() else Path(__file__).resolve().parents[1] / "lab" / "runs" / run
    path = path / "habits.jsonl" if path.is_dir() else path
    if not path.exists():
        raise SystemExit(f"There is no {path}. mac/selfplay.py writes it, a first line after the first round.")
    lines = [json.loads(x) for x in open(path, encoding="utf-8") if x.endswith("\n")]
    if not lines:
        raise SystemExit(f"{path} is still empty.")
    new, old = lines[-hours:], lines[:max(0, min(hours, len(lines) - hours))]
    (kinds, items), (kinds0, items0) = together(new), together(old)
    print(f"{path.parent.name}: {len(new)} lines up to {new[-1]['at']} ({new[-1]['decisions'] / 1e6:,.1f} M decisions)"
          + (f", next to the first {len(old)} up to {old[-1]['at']}" if old else "; nothing older to compare with yet"))
    alarms = []
    for name, row in kinds.items():
        before = kinds0.get(name)
        if before and min(row[0], before[0]) >= ENOUGH and abs(row[2] / row[0] / max(1e-9, before[2] / before[0]) - 1) > FAR:
            alarms.append(f"randomness at {name}: {before[2] / before[0]:.3f} -> {row[2] / row[0]:.3f}")
    for table in WATCHED:
        now, then = hardly(items.get(table, {})), hardly(items0.get(table, {}))
        if now:
            alarms.append(f"{NAMES[table]}: {len(now)} never taken (under {HARDLY:.0%} of at least {OFTEN} offers)" + (f", {len(then)} at the start" if old else "")
                          + ": " + ", ".join(now[:12]) + (f" and {len(now) - 12} more" if len(now) > 12 else ""))
    print("\n".join(["ALARMS"] + ["  " + a for a in alarms]) if alarms else "no alarms")
    print(f"\n{'kind of decision':26}{'decisions':>10}{'options':>9}{'randomness':>12}{'at start':>10}{'favourite':>11}{'sure':>7}")
    for name, row in sorted(kinds.items(), key=lambda x: -x[1][0]):
        before = kinds0.get(name)
        print(f"{name:26}{row[0]:>10,}{row[1] / row[0]:>9.1f}{row[2] / row[0]:>12.3f}{(f'{before[2] / before[0]:.3f}' if before else '-'):>10}{row[3] / row[0]:>11.1%}{row[4] / row[0]:>7.1%}")
    for table in TABLES:
        rows = sorted(((k, v) for k, v in items.get(table, {}).items() if v[0] >= (1 if everything else OFTEN // 4)), key=lambda x: x[1][1] / x[1][0])
        if not rows:
            continue
        print(f"\n{NAMES[table]}: chance to take it when offered{'' if everything else ' (the lowest and the highest)'}")
        for name, row in rows if everything or len(rows) <= 14 else rows[:10] + rows[-4:]:
            before = items0.get(table, {}).get(name)
            print(f"  {name[:44]:44}{row[0]:>8,} offers{row[1] / row[0]:>8.2%}{('  at start ' + format(before[1] / before[0], '.2%')) if before and before[0] >= OFTEN // 4 else ''}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="a training's folder name in lab/runs, or a habits.jsonl file")
    p.add_argument("--hours", type=int, default=6, help="how many lines make up 'now': one an hour, and one more after every start")
    p.add_argument("--all", action="store_true", help="every row of every table")
    args = p.parse_args()
    show(args.run, max(1, args.hours), args.all)


if __name__ == "__main__":
    sys.exit(main())
