"""Checks that the bigger design in C# (src/SimHost/CardNet.cs) and in PyTorch (CardByCard in nets.py) agree.
Game copies play with made-up weights; PyTorch then works out every one of their decisions again.

    python training/check_cards.py                       game copies from lab/SimHostRun
    python training/check_cards.py --build FOLDER        game copies from a build elsewhere, for example a scratch folder
    python training/check_cards.py --actor [--build FOLDER]   the game copies ask the graphics chip instead (training/actor.py)

The win chance is not sent back by the game copies, so it is not compared; it comes from the same place as the value.
It also says how fast the game copies play with it, and checks that regent's design still plays as before in the same build."""
import argparse
import copy
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import worker  # noqa: E402
from model import RunNet  # noqa: E402
from nets import CardByCard  # noqa: E402
from train import Data  # noqa: E402


def lab_with(build, folder):
    """A stand-in for lab whose SimHostRun is the given build, with logs of its own; nothing is written into lab."""
    for program in ("SimHostRun", "SimHostGpu"):
        (folder / program / "bin/Release").mkdir(parents=True)
        os.symlink(Path(build).resolve(), folder / program / "bin/Release/net9.0")
    (folder / "logs").mkdir()
    return folder


def live(net, seed):
    """Random weights everywhere. A fresh model's blocks add nothing yet (their last layers start at zero) and its norms
    are plain, so with fresh weights the attention would go untested."""
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return net


def compare(net, parts, info):
    data = Data([p[0] for p in parts], info, "cpu")
    worst = {"move": 0.0, "value": 0.0}
    with torch.no_grad():
        for at in torch.arange(data.n).split(512):
            b = data.take(at)
            scores, value, _ = net(b)
            if value.dim() == 2:
                value = net.value_of(value)
            logs = torch.log_softmax(scores, -1).gather(1, b["actions"].unsqueeze(1)).squeeze(1)
            worst["move"] = max(worst["move"], (logs - b["log_probs"]).abs().max().item())
            worst["value"] = max(worst["value"], (value - data.flat["values"][at]).abs().max().item())
    return data.n, worst, (~data.fight).float().mean().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--build", help="folder with the SimHost.dll to check")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--decisions", type=int, default=1500, help="per game copy")
    p.add_argument("--actor", action="store_true", help="the graphics chip chooses for the game copies")
    p.add_argument("--speed-copies", type=int, nargs="*", default=[], help="with --actor: also measure the speed with this many game copies")
    p.add_argument("--speed-decisions", type=int, default=0, help="with --speed-copies: decisions per game copy (long enough to get past warming up)")
    p.add_argument("--mlx", action="store_true", help="with --actor: the graphics chip answers in Apple's MLX (training/mac/brain_mlx.py)")
    args = p.parse_args()
    scratch = tempfile.TemporaryDirectory(prefix="check-cards-")
    if args.build:
        worker.LAB = lab_with(args.build, Path(scratch.name))
    torch.set_num_threads(4)
    if args.actor:
        return with_actor(args)
    workers = [worker.Worker(i, "check-cards-", quiet=True) for i in range(args.workers)]
    try:
        info = workers[0].info
        torch.manual_seed(1)
        net = live(CardByCard(info), 2).eval()
        torch.nn.init.normal_(net.score2.weight, std=0.3)  # spread the scores so a mismatch would show
        torch.nn.init.normal_(net.value.weight, std=0.05)
        weights = net.flat()
        print(f"card by card: {len(weights):,} weights (regent's design: {info['weights']:,})")

        def play(i, w, ws):
            w.load(ws)
            return w.collect(args.decisions, 1 + i * 100000, [0, 10][i % 2], 0.95)

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(len(workers)) as pool:
            t = time.time()
            parts = list(pool.map(lambda iw: play(*iw, weights), enumerate(workers)))
            seconds = time.time() - t
        n, worst, between = compare(net, parts, info)
        print(f"{len(workers)} game copies played {n:,} decisions ({between:.0%} between fights) in {seconds:.0f} s: {n / seconds:,.0f} decisions/s, {n / seconds / len(workers):,.1f} per copy")
        print(f"largest difference between PyTorch and C#: move {worst['move']:.1e}, value {worst['value']:.1e}")
        # The same decisions against a model that is slightly wrong (two blocks swapped) must not match: the check can see the blocks.
        wrong = CardByCard(info).eval()
        wrong.load_state_dict(net.state_dict())
        wrong.blocks[0], wrong.blocks[1] = wrong.blocks[1], wrong.blocks[0]
        _, off, _ = compare(wrong, parts, info)
        print(f"against a model with two blocks swapped: move {off['move']:.1e}, value {off['value']:.1e} (must be large)")
        ok = worst["move"] < 1e-3 and worst["value"] < 1e-3 and off["move"] > 1e-2

        small = live(RunNet(info), 3).eval()
        torch.nn.init.normal_(small.option3.weight, std=0.3)
        torch.nn.init.normal_(small.value.weight, std=0.05)
        with ThreadPoolExecutor(len(workers)) as pool:
            t = time.time()
            parts = list(pool.map(lambda iw: play(*iw, small.flat()), enumerate(workers)))
            seconds = time.time() - t
        n2, worst2, _ = compare(small, parts, info)
        print(f"regent's design in the same build: {n2:,} decisions, {n2 / seconds:,.0f}/s, largest difference move {worst2['move']:.1e}, value {worst2['value']:.1e}")
        ok = ok and worst2["move"] < 1e-3 and worst2["value"] < 1e-3
        print("PASSED" if ok else "FAILED")
        return 0 if ok else 1
    finally:
        for w in workers:
            w.stop()
        scratch.cleanup()


def with_actor(args):
    """The game copies send each decision to the graphics chip (training/actor.py and src/SimHost/Remote.cs)."""
    from concurrent.futures import ThreadPoolExecutor
    from actor import DEVICE, Actor
    first = worker.Worker(0, "check-cards-", quiet=True)
    info = first.info
    first.stop()
    net = live(CardByCard(info), 2).eval()
    torch.nn.init.normal_(net.score2.weight, std=0.3)
    torch.nn.init.normal_(net.value.weight, std=0.05)
    ok = True
    for round_, copies in enumerate([args.workers, *args.speed_copies]):
        exact = round_ == 0  # 32-bit and compared closely; the speed rounds run in bfloat16, as in training
        actor = Actor(copies, info)
        if args.mlx:
            sys.path.insert(0, str(Path(__file__).parent / "mac"))
            from brain_mlx import MlxBrain
            actor.net = MlxBrain(net, info, half=not exact)
        else:
            actor.net, actor.half = copy.deepcopy(net).to(DEVICE), not exact
        workers = [worker.Worker(i, "check-cards-", quiet=True, actor=actor) for i in range(copies)]
        try:
            per = args.decisions if exact else args.speed_decisions or max(200, args.decisions * args.workers // copies)
            with ThreadPoolExecutor(copies) as pool:
                t, b0, a0 = time.time(), actor.batches, actor.answered
                parts = list(pool.map(lambda iw: iw[1].collect(per, 1 + iw[0] * 100000, [0, 10][iw[0] % 2], 0.95), enumerate(workers)))
                seconds = time.time() - t
            n = sum(len(p[0]["actions"]) for p in parts)
            batch = (actor.answered - a0) / max(1, actor.batches - b0)
            print(f"{copies} game copies asking the graphics chip ({'32-bit' if exact else 'bfloat16, as in training'}): {n:,} decisions in {seconds:.0f} s, "
                  f"{n / seconds:,.0f} decisions/s, {batch:.1f} questions per batch, chip busy {actor.busy / seconds:.0%}")
            n, worst, _ = compare(net, parts, info)
            print(f"largest difference between the answers the games got and PyTorch: move {worst['move']:.1e}, value {worst['value']:.1e}")
            if not exact:
                # bfloat16, as in training, rounds much more (about 0.1); a broken model is off by 0.4 or more.
                ok = ok and worst["move"] < 0.3 and worst["value"] < 0.3
            if exact:
                # MLX on the graphics chip rounds its 32-bit sums differently (about 3e-3 on scores; on the processor it matches to 3e-6).
                # A wrong model is off by 0.3 or more.
                ok = worst["move"] < (3e-2 if args.mlx else 1e-3) and worst["value"] < (3e-2 if args.mlx else 1e-3)
        finally:
            for w in workers:
                w.stop()
            actor.stop()
    print("PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
