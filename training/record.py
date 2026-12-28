"""Records whole runs of a trained model, so that new models can be taught from the same games.
Usage: record.py <run to copy the teacher from> <rounds> [--level 10] [--workers 3]"""
import argparse
import shutil
import time

import numpy as np
import torch

from model import RunNet
from worker import LAB, Workers

HALF = ("globals", "card_data", "enemy_data", "power_amounts", "relic_amounts", "option_data")  # small numbers that lose nothing that matters in half precision


def small(name, a):
    return a.astype(np.float16) if name in HALF else a.astype(np.int16) if a.dtype == np.int32 else a


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("rounds", type=int)
    p.add_argument("--level", type=int, default=10)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--share", type=int, default=32768, help="decisions per worker and round")
    args = p.parse_args()
    out = LAB / "lessons"
    out.mkdir(exist_ok=True)
    shutil.copy2(LAB / "runs" / args.run / "latest.pt", out / "teacher.pt")
    old = torch.load(out / "teacher.pt", map_location="cpu", weights_only=True)
    net = RunNet(old["info"])
    net.load_state_dict(old["net"])
    weights = net.flat()
    workers = Workers(args.workers, "record-", True)
    began, total, won = time.time(), 0, []
    for k in range(args.rounds):
        def play(i, w):
            w.load(weights)
            return i, w.collect(args.share, 1_200_000_000 + i * 20_000_000 + workers.restarts * 997, args.level, 0.99)
        for i, (batch, runs, _) in workers.each(play):
            if max(int(a.max(initial=0)) for a in batch.values() if a.dtype == np.int32) > 32767:
                raise SystemExit("A number does not fit.")
            np.savez(out / f"games_{k:03}_{i}.npz", **{n: small(n, a) for n, a in batch.items()})
            total += len(batch["actions"])
            won += runs[:, 0].tolist()
        print(f"round {k + 1}/{args.rounds}: {total:,} decisions, {len(won)} runs, won {np.mean(won):.1%}, {total / (time.time() - began):,.0f} per second", flush=True)
    workers.stop()


if __name__ == "__main__":
    main()