"""Records whole runs of a trained model, so that new models can be taught from the same games.
Usage: record.py <run to copy the teacher from> <rounds> [--level 10] [--workers 3]
       record.py regent 0 --to lab/runs/regent-recorded/lessons --keep 64 --workers 12
           without end (until a file STOP in that folder), numbered as train.py --lessons numbers them, so that
           designs.py follow and training/mac/follow.py can learn from them while they come; only the newest --keep files stay."""
import argparse
import shutil
import time
from pathlib import Path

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
    p.add_argument("--to", type=Path, help="folder for the games (default lab/lessons)")
    p.add_argument("--keep", type=int, default=0, help="keep only the newest this many files (0: all)")
    args = p.parse_args()
    out = args.to or LAB / "lessons"
    out.mkdir(parents=True, exist_ok=True)
    stop = out / "STOP"
    stop.unlink(missing_ok=True)
    numbered = args.to is not None
    first = max((int(f.stem[6:]) for f in out.glob("games_*.npz") if f.stem[6:].isdigit()), default=0) + 1 if numbered else 0
    shutil.copy2(LAB / "runs" / args.run / "latest.pt", out / "teacher.pt")
    old = torch.load(out / "teacher.pt", map_location="cpu", weights_only=True)
    net = RunNet(old["info"])
    net.load_state_dict(old["net"])
    weights = net.flat()
    workers = Workers(args.workers, "record-", True)
    began, total, won = time.time(), 0, []
    k = 0
    while (args.rounds == 0 or k < args.rounds) and not stop.exists():
        def play(i, w):
            w.load(weights)
            # Other games for every file: each file number has its own 1,000 seeds (a round has about 60 runs per game copy).
            seed = 1_200_000_000 + (first + k * args.workers + i) * 1000 if numbered else 1_200_000_000 + i * 20_000_000 + workers.restarts * 997
            return i, w.collect(args.share, seed, args.level, 0.99)
        for i, (batch, runs, _) in workers.each(play):
            if max(int(a.max(initial=0)) for a in batch.values() if a.dtype == np.int32) > 32767:
                raise SystemExit("A number does not fit.")
            name = f"games_{first + k * args.workers + i:07}.npz" if numbered else f"games_{k:03}_{i}.npz"
            np.savez(out / "part.npz", **{n: small(n, a) for n, a in batch.items()})
            (out / "part.npz").replace(out / name)  # whole files only, for a reader that is watching
            total += len(batch["actions"])
            won += runs[:, 0].tolist()
        if args.keep:
            for old_file in sorted(out.glob("games_*.npz"))[:-args.keep]:
                old_file.unlink()
        k += 1
        print(f"round {k}/{args.rounds or 'no end'}: {total:,} decisions, {len(won)} runs, won {np.mean(won):.1%}, {total / (time.time() - began):,.0f} per second", flush=True)
    workers.stop()


if __name__ == "__main__":
    main()