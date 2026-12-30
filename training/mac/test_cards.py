"""The Ascension 10 test of the bigger design, played through the graphics chip (actor.py, answers in MLX).
The same 480 numbered runs as train.py's test, so the result compares with regent's tests.

    python training/mac/test_cards.py                          the newest save in lab/runs/follow-cards
    python training/mac/test_cards.py --save FILE --copies 64

Needs the game program for this route in lab/SimHostGpu (built from src/SimHost). Appends to tests.jsonl next to the save."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from actor import Actor  # noqa: E402
from brain_mlx import MlxBrain  # noqa: E402
from nets import CardByCard  # noqa: E402
from train import score, show  # noqa: E402
from worker import LAB, Workers  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--save", type=Path, default=LAB / "runs" / "follow-cards" / "latest.pt")
    p.add_argument("--copies", type=int, default=64)
    p.add_argument("--runs", type=int, default=480)
    p.add_argument("--ascension", type=int, default=10)
    p.add_argument("--gather-ms", type=float, default=0, help="wait at most this long for the games answered last to ask again; 0: off")
    args = p.parse_args()
    save = torch.load(args.save, map_location="cpu", weights_only=True)
    info = save["info"]
    net = CardByCard(info).eval()
    net.load_state_dict(save.get("steady", save["net"]))
    actor = Actor(args.copies, info)
    actor.net, actor.gather = MlxBrain(net, info), args.gather_ms / 1000
    workers = Workers(args.copies, "test-cards-", True, actor)
    try:
        if any(workers.info[k] != info[k] for k in ("cards", "relics", "monsters", "words", "powers", "potions", "marks")):
            raise SystemExit("The game's lists differ from the save's: carry the save over first (carry_over.py).")
        began = time.time()
        runs, notes = workers.test(0, args.ascension, 900_000_000, args.runs)
        seconds = time.time() - began
        line = dict(kind="test", at=time.strftime("%Y-%m-%d %H:%M"), decisions=save.get("decisions"), seconds=round(seconds), **score(runs))
        print(show(f"ascension {args.ascension}, {save.get('decisions', 0) / 1e6:,.1f} M decisions taught", line), f"in {seconds / 60:.1f} min,",
              f"{actor.answered / seconds:,.0f} decisions/s, {actor.answered / max(1, actor.batches):.1f} per batch", flush=True)
        problems = {k: v for n in notes for k, v in n["problems"].items()}
        if problems:
            print("problems:", problems)
        with open(args.save.parent / "tests.jsonl", "a") as f:
            f.write(json.dumps(dict(line, ascension=args.ascension)) + "\n")
    finally:
        workers.stop()
        actor.stop()


if __name__ == "__main__":
    main()
