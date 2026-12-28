"""How fast does the card-by-card design learn on this Mac, as it is and with the changes in this folder?
Same decisions (speed.pieces(4096) after torch.manual_seed(1)), same losses, gradient clipping and Adam step as speed.measure,
4,096 decisions per update, and the clock stops only when the work is really finished.
  python training/mac/bench.py [--seconds 30] [--only mlx|torch] [--budget 4000] [--fresh 30]"""
import argparse
import os
import platform
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import mlx.core as mx
import torch

import cards_mlx as cm
import regroup
import speed
from nets import DESIGNS, CardByCard

INFO, BATCH = speed.INFO, 4096


def report(name, speeds, extra=""):
    """As speed.measure: the first step only warms up, and the mean of the best third counts."""
    best = sorted(speeds[1:], reverse=True)
    best = best[:max(1, len(best) // 3)]
    print(f"{name:<46} {sum(best) / len(best):7,.0f} decisions per second ({len(speeds)} steps){extra}", flush=True)
    return sum(best) / len(best)


def mlx_data(pieces, step):
    data = [(cm.inputs(b), cm.slots_for(cm.inputs(b), INFO["inFightAt"], step)) for b in pieces]
    mx.eval(data)
    return data


def shape(piece):
    b, slots = piece
    return (slots.shape[0],) + tuple(v.shape[1] if v.ndim > 1 else v.shape[0] for _, v in sorted(b.items()))


def mlx_measure(name, batches, seconds, fast=True, split=False, eval_every=8):
    """batches: one or more lists of pieces; the steps go through them in turn.
    split: compile only the layers (see cards_mlx.Cards), so new widths need no new compiled code."""
    torch.manual_seed(1)
    learner = cm.Learner(cm.Cards(INFO, fast=fast, compile_stack=split), cm.from_torch(CardByCard(INFO)), BATCH, compiled=not split, eval_every=eval_every)
    mx.reset_peak_memory()
    speeds, began, seen, new = [], time.perf_counter(), set(), []
    while time.perf_counter() - began < seconds or len(speeds) < max(4, len(batches)):
        data = batches[len(speeds) % len(batches)]
        shapes = {shape(p) for p in data}
        new.append(len(shapes - seen))
        seen |= shapes
        t = time.perf_counter()
        learner.step(data)  # ends with mx.eval: everything is computed
        speeds.append(BATCH / (time.perf_counter() - t))
    extra = f", first step {BATCH / speeds[0]:.1f} s, peak memory {mx.get_peak_memory() / 2 ** 30:.1f} GB"
    if len(batches) > 1:
        fresh = [BATCH / s for s, k in zip(speeds[1:len(batches)], new[1:len(batches)])]
        later = [(BATCH / s, k) for s, k in zip(speeds[len(batches):], new[len(batches):])]
        extra += (f"\n{'':<46} {len(batches)} different batches: piece shapes {len(seen)}, new ones per step after the first {new[1:len(batches)]};"
                  f" first pass {sum(fresh) / max(1, len(fresh)):.2f} s a step")
    return report(name, speeds, extra)


def torch_measure(name, make, pieces, seconds):
    torch.manual_seed(1)
    torch.mps.empty_cache()
    speed.measure(name, make(INFO).to("mps"), pieces, BATCH, "mps", seconds)
    print(f"{'':<46} memory held by PyTorch afterwards {torch.mps.driver_allocated_memory() / 2 ** 30:.1f} GB", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=float, default=30)
    p.add_argument("--only", choices=("mlx", "torch"))
    p.add_argument("--budget", type=int, default=4000, help="places a piece for card-by-card")
    p.add_argument("--summary-budget", type=int, default=12_500)
    p.add_argument("--fresh", type=int, default=30, help="different batches in turn, as in real training, to see how often new code must be compiled; 0 = skip")
    a = p.parse_args()
    print(f"{platform.system()} {platform.machine()}, PyTorch {torch.__version__}, MLX {mx.__version__}, {a.seconds:.0f} seconds each", flush=True)
    torch.manual_seed(1)
    original = speed.pieces(BATCH, INFO, "cpu", CardByCard.budget)
    budget = a.budget
    print("card-by-card design")
    if a.only != "mlx":
        torch_measure("PyTorch, as in speed.py", CardByCard, [{k: v.to("mps") for k, v in b.items()} for b in original], a.seconds)
        torch_measure(f"PyTorch, regrouped, {budget:,} places a piece", CardByCard, regroup.by_length(original, INFO["inFightAt"], "mps", budget), a.seconds)
    if a.only != "torch":
        pieces = regroup.by_length(original, INFO["inFightAt"], "cpu", budget)
        mlx_measure(f"MLX bf16, regrouped, {budget:,} places a piece", [mlx_data(pieces, 1)], a.seconds)
        pieces = regroup.by_length(original, INFO["inFightAt"], "cpu", budget, rounded=True)
        mlx_measure("MLX bf16, as above with fixed shapes", [mlx_data(pieces, regroup.LENGTH_STEP)], a.seconds)
        if a.fresh:
            batches = []
            for seed in range(1, a.fresh + 1):
                torch.manual_seed(seed)
                pieces = regroup.by_length(speed.pieces(BATCH, INFO, "cpu", CardByCard.budget), INFO["inFightAt"], "cpu", budget, rounded=True)
                batches.append(mlx_data(pieces, regroup.LENGTH_STEP))
            mlx_measure("MLX bf16, fixed shapes, new decisions each step", batches, a.seconds)
    if a.only != "mlx":
        print("summary design")
        summary = DESIGNS["summary"]
        for label, b in (("as in speed.py", summary.budget), (f"{a.summary_budget:,} places a piece", a.summary_budget)):
            torch.manual_seed(1)
            torch_measure(f"PyTorch, {label}", summary, speed.pieces(BATCH, INFO, "mps", b), a.seconds)


if __name__ == "__main__":
    main()
