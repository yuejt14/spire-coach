"""Writes a training's model for the Spire Coach mod: model.bin (the weights, in the order Net.cs reads them) and model.json
(the word lists the model learned with, and where it stood). The mod reads both from its folder.

    python training/export_model.py regent             writes lab/mod-model/
    python training/export_model.py regent --to DIR
    python training/export_model.py selfplay-cards-ppo2 --design cards --save best.pt

It reads the save only; a running training is not disturbed. The weights are the averaged model that plays the tests."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from model import RunNet  # noqa: E402
from nets import CardByCard  # noqa: E402

LAB = Path(__file__).resolve().parent.parent / "lab"
LISTS = ["cards", "marks", "powers", "monsters", "relics", "potions", "words"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="the training's name, for example regent")
    p.add_argument("--to", type=Path, help="where to write (default lab/mod-model, or lab/mod-model-cards for the bigger design)")
    p.add_argument("--save", default="latest.pt", help="which save in the training's folder, for example best.pt (the best-tested model)")
    p.add_argument("--design", choices=("regent", "cards"), default="regent", help="cards: the bigger design (card by card), as the teaching loop saves it")
    args = p.parse_args()
    args.to = args.to or LAB / ("mod-model" if args.design == "regent" else "mod-model-cards")

    folder = LAB / "runs" / args.run
    save = torch.load(folder / args.save, map_location="cpu", weights_only=False)
    info = save["info"]
    net = RunNet(info) if args.design == "regent" else CardByCard(info)
    net.load_state_dict(save.get("steady", save["net"]))
    weights = net.flat().astype("<f4")
    expected = info["weights"] if args.design == "regent" else sum(p.numel() for p in CardByCard(info).parameters())
    if len(weights) != expected:
        raise SystemExit(f"The model has {len(weights)} weights, but the game side expects {expected}.")

    tested = None
    tests = folder / "tests.jsonl"
    if tests.exists():
        for line in tests.read_text().splitlines():
            t = json.loads(line)
            if "a10" in t:
                tested = dict(decisions=t["decisions"], ascension=10, won=round(t["a10"]["win"], 4), act1=round(t["a10"]["act1"], 4),
                              act2=round(t["a10"]["act2"], 4), runs=t["a10"]["runs"])
            elif "win" in t and t["decisions"] == save["decisions"]:  # self-play's tests are at ascension 10; take the one of this save
                tested = dict(decisions=t["decisions"], ascension=10, won=round(t["win"], 4), act1=round(t["act1"], 4), act2=round(t["act2"], 4), runs=t["runs"])

    meta = dict(run=args.run, save=args.save, exported=time.strftime("%Y-%m-%d %H:%M"), decisions=save["decisions"], rounds=save["step"], rules=save.get("rules"),
                weights=len(weights), tested=tested, **{k: info[k] for k in LISTS},
                **{k: info[k] for k in ["cardRows", "kinds", "fightKinds", "inFightAt", "globalSize", "cardSize", "enemySize", "optionSize"]})
    args.to.mkdir(parents=True, exist_ok=True)
    (args.to / "model.bin").write_bytes(weights.tobytes())
    (args.to / "model.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    won = f", A10 test {tested['won']:.1%} won at {tested['decisions'] / 1e6:,.0f} M" if tested else ""
    print(f"wrote {args.to}: {len(weights):,} weights from {save['decisions']:,} decisions{won}")


if __name__ == "__main__":
    main()
