"""Checks that PyTorch and the C# version of the model agree, and that the credit for each decision is worked out right.
With a number behind it, also scores random and rule-based play over that many runs."""
import sys
import time

import numpy as np
import torch

from model import RunNet
from train import Data, score, show
from worker import Workers

workers = Workers(12)
info = workers.info
print(", ".join(f"{len(info[k])} {k}" for k in ("cards", "marks", "powers", "monsters", "relics", "potions", "words")), f"; {info['weights']:,} weights")
torch.manual_seed(1)
net = RunNet(info).cuda()
torch.nn.init.normal_(net.option3.weight, std=0.3)  # spread the scores so a mismatch would show
torch.nn.init.normal_(net.value.weight, std=0.05)
weights = net.flat()
assert len(weights) == info["weights"], (len(weights), info["weights"])


def play(i, w):
    w.load(weights)
    return w.collect(4000, 1 + i * 100000, [0, 10][i % 2], 0.95)


workers.each(play)  # lets the just-in-time compiler settle
t = time.time()
parts = workers.each(play)
print(f"play with an untrained model: {sum(len(p[0]['actions']) for p in parts) / (time.time() - t):,.0f} decisions/s")
data = Data([p[0] for p in parts], info, "cuda")
worst = {"move": 0.0, "value": 0.0}
kinds = torch.zeros(info["kinds"], dtype=torch.long)
with torch.no_grad():
    for at in torch.arange(data.n, device="cuda").split(4096):
        b = data.take(at)
        scores, value, win = net(b)
        logs = torch.log_softmax(scores, -1).gather(1, b["actions"].unsqueeze(1)).squeeze(1)
        worst["move"] = max(worst["move"], (logs - b["log_probs"]).abs().max().item())
        worst["value"] = max(worst["value"], (value - data.flat["values"][at]).abs().max().item())
        kinds += torch.bincount(b["option_kinds"][b["option_mask"] > 0], minlength=info["kinds"]).cpu()
print(f"largest difference between PyTorch and C# over {data.n:,} decisions: move {worst['move']:.1e}, value {worst['value']:.1e}")
print("options seen of each kind:", kinds.tolist(), " share of decisions between fights:", f"{(~data.fight).float().mean():.1%}")
print("most cards, enemies, relics, powers, pile cards, options, words, links:", data.counts.max(0).values.tolist())
print("runs that broke:", {k: v for p in parts for k, v in p[2]["problems"].items()}, " unknown words:", {k: v for p in parts for k, v in p[2]["unknownWords"].items()},
      " game errors:", sum(p[2]["gameErrors"] for p in parts))
if len(sys.argv) > 1:
    for player, name in ((1, "random"), (2, "rules + random choices")):
        for ascension in (0, 10):
            t = time.time()
            runs, notes = workers.test(player, ascension, 900_000_000, int(sys.argv[1]))
            print(show(f"{name} A{ascension}", score(runs)), f"{time.time() - t:.0f}s", {k: v for n in notes for k, v in n["problems"].items()} or "")
workers.stop()
