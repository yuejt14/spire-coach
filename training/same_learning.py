"""Does another computer learn the same from the same games?
  same_learning.py record RUN   on a PC with the game: plays a few games with RUN's model, learns from them once, and keeps games and result in lab/same_learning.pt
  same_learning.py check        anywhere: learns from the same games in the same order and compares
  same_learning.py try          anywhere, needs nothing: learns from made-up games on the processor and on the graphics chip, and compares those two"""
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from model import RunNet
from speed import INFO
from train import Data, best_device, best_pieces, learn, settle
from worker import LAB, Workers

FILE = LAB / "same_learning.pt"
ARGS = SimpleNamespace(epochs=3, minibatch=8192, clip=0.2, entropy=0.01, gpu_load=1.0)


def once(kept, device, pieces=0):
    """One round of learning, exactly like in the training."""
    net = RunNet(kept["info"]).to(device)
    net.load_state_dict(kept["net"])
    opt = torch.optim.Adam(net.parameters(), lr=2e-4, eps=1e-5)
    if kept["opt"]:
        opt.load_state_dict(kept["opt"])
    for group in opt.param_groups:
        group["lr"] = 2e-4
    before = net.flat()
    data = Data([{k: v.numpy() for k, v in kept["games"].items()}], kept["info"], device)
    torch.manual_seed(1)
    settle(device)
    t = time.time()
    stats = learn(net, opt, data, SimpleNamespace(**vars(ARGS), pieces=pieces or best_pieces(device)))
    settle(device)
    return net.flat() - before, stats, data.n * stats["epochs"] / (time.time() - t)


def record(run):
    old = torch.load(LAB / "runs" / run / "latest.pt", map_location="cpu", weights_only=True)
    workers = Workers(3, "same-", True)
    net = RunNet(old["info"])
    net.load_state_dict(old["net"])
    weights = net.flat()

    def play(i, w):
        w.load(weights)
        return w.collect(16384, 40_000_000 + i * 1_000_000, old["level"], 0.95)
    parts = workers.each(play)
    workers.stop()
    games = {k: torch.from_numpy(np.concatenate([p[0][k] for p in parts])) for k in parts[0][0]}
    kept = dict(net=old["net"], opt=old["opt"], info=old["info"], games=games)
    moved, stats, _ = once(kept, best_device())
    torch.save(kept | dict(moved=torch.from_numpy(moved), stats=stats), FILE)
    print(f"kept {len(games['actions']):,} decisions, {FILE.stat().st_size / 1e6:.0f} MB")


def made_up(n=24576):
    """Games like real ones in size, with random contents."""
    luck = np.random.default_rng(1)
    average, most = (4.6, 1.1, 7.0, 3.2, 33.8, 5.6, 1.4, 4.3), (40, 5, 24, 20, 110, 60, 5, 45)
    counts = np.stack([np.minimum(np.round(luck.exponential(a, n)), m) for a, m in zip(average, most)], 1).astype(np.int32)
    counts[:, 5] = np.maximum(counts[:, 5], 1)
    counts[:, 7] *= counts[:, 0] > 0
    whose = [np.repeat(np.arange(n), counts[:, k]) for k in range(8)]
    ids = lambda k, top: luck.integers(0, top, len(whose[k])).astype(np.int32)
    within = lambda k, tops, low=0: (low + np.floor(luck.random(len(whose[k])) * tops[whose[k]])).astype(np.int32)
    data = lambda k, width: luck.normal(size=len(whose[k]) * width).astype(np.float32)
    globals_ = luck.normal(size=(n, INFO["globalSize"])).astype(np.float32)
    globals_[:, INFO["inFightAt"]] = luck.random(n) < 0.8
    cards, marks, relics, words = INFO["cardRows"], len(INFO["marks"]), len(INFO["relics"]), len(INFO["words"])
    return dict(counts=counts.reshape(-1), card_ids=ids(0, cards), card_marks=ids(0, marks), card_data=data(0, INFO["cardSize"]), enemy_ids=ids(1, len(INFO["monsters"])),
                enemy_data=data(1, INFO["enemySize"]), relic_ids=ids(2, relics), relic_amounts=data(2, 1), power_owners=within(3, counts[:, 1] + 1), power_ids=ids(3, len(INFO["powers"])),
                power_amounts=data(3, 1), pile_kinds=ids(4, 5), pile_cards=ids(4, cards), pile_marks=ids(4, marks), option_kinds=ids(5, INFO["kinds"]), option_words=ids(5, words),
                option_relics=ids(5, relics), option_enemies=within(5, counts[:, 1] + 1, -1), option_data=data(5, INFO["optionSize"]), words=ids(6, words),
                link_options=within(7, counts[:, 5]), link_cards=within(7, counts[:, 0]), actions=np.floor(luck.random(n) * counts[:, 5]).astype(np.int32), globals=globals_.reshape(-1),
                log_probs=-np.log(counts[:, 5]).astype(np.float32), values=luck.random(n).astype(np.float32), advantages=(luck.normal(size=n) * 0.2).astype(np.float32),
                returns=luck.random(n).astype(np.float32), win_returns=(luck.random(n) < 0.1).astype(np.float32))


def rehearse():
    torch.manual_seed(1)
    kept = dict(info=INFO, net=RunNet(INFO).state_dict(), opt=None, games={k: torch.from_numpy(v) for k, v in made_up().items()})
    moved, stats, _ = once(kept, "cpu")
    compare(kept | dict(moved=torch.from_numpy(moved), stats=stats), best_device())


def check(device, pieces=0):
    compare(torch.load(FILE, map_location="cpu", weights_only=True), device, pieces)


def compare(kept, device, pieces=0):
    moved, stats, speed = once(kept, device, pieces)
    there = kept["moved"].numpy()
    alike = float(moved @ there / (np.linalg.norm(moved) * np.linalg.norm(there)))
    print(f"on {device}: {speed:,.0f} decisions per second")
    print(f"the weights moved {np.linalg.norm(moved):.4f} here and {np.linalg.norm(there):.4f} there, in the same direction to {alike:.1%}")
    for k, v in stats.items():
        print(f"  {k:<14} here {v:10.5f}   there {kept['stats'][k]:10.5f}")
    if not np.isfinite(moved).all():
        print("BROKEN NUMBERS")


if __name__ == "__main__":
    if sys.argv[1] == "record":
        record(sys.argv[2])
    elif sys.argv[1] == "try":
        rehearse()
    else:
        check(sys.argv[2] if len(sys.argv) > 2 else best_device())
