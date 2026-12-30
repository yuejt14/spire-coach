"""The bigger design (card by card) learning from its own games on a Mac: the games ask the graphics chip (actor.py), which
answers in MLX (brain_mlx.py), and the learning is in MLX too (PPO, as designs.py learn). About ten times as fast as
designs.py train on a Mac, whose learning in PyTorch manages about 450 decisions a second.

    python training/mac/selfplay.py --start lab/runs/follow-cards/latest.pt --teacher lab/runs/regent-recorded/lessons/teacher.pt

Runs until a file STOP in lab/runs/selfplay-cards; saves every 10 minutes (as PyTorch, the format of designs.py) and goes on
from the save; tests at Ascension 10 every hour with the averaged model, on the same 480 runs as train.py, and keeps the
best-scoring save as best.pt (its "steady" model is the one tested; best.json says how well it did).
For the first --guide-minutes it is also pulled towards the teacher's choices, less and less (as designs.py train)."""
import argparse
import copy
import json
import os
import shutil
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import cards_mlx as cm  # noqa: E402
from actor import Actor  # noqa: E402
from brain_mlx import MlxBrain  # noqa: E402
from follow import Follower, Lessons, from_save, shell, teacher, to_save  # noqa: E402
from train import Data, score, show  # noqa: E402
from worker import LAB, Workers  # noqa: E402


class Round(Lessons):
    """One round of games in pieces of fixed shapes (as follow.Lessons), with what PPO needs for every decision."""

    def __init__(self, data, info, guide, budget, args, guided):
        super().__init__(data, info, guide, budget)
        raw, fight = data.flat["advantages"].numpy(), data.fight.numpy()
        adv = np.zeros_like(raw)
        for group in (fight, ~fight):  # fight moves and choices between fights are judged each on their own scale
            if group.sum() > 1:
                adv[group] = (raw[group] - raw[group].mean()) / (raw[group].std() + 1e-6)
        self.each |= dict(actions=data.flat["actions"].numpy().astype(np.int32), log_probs=data.flat["log_probs"].numpy(), adv=adv.astype(np.float32),
                          keep_open=np.where(fight, args.entropy_fight, args.entropy_run).astype(np.float32), guided=np.full(data.n, guided, np.float32))


def losses(model, w, b, slots):
    """designs.py learn for one piece, summed: the clipped policy step, value and win, open choices, and while guided the teacher."""
    scores, value, win = model(w, b, slots)
    logs = cm.log_softmax(scores)
    new = mx.take_along_axis(logs, b["actions"][:, None], axis=1)[:, 0]
    moved = new - b["log_probs"]
    ratio = mx.exp(moved)
    policy = -mx.minimum(ratio * b["adv"], mx.clip(ratio, 0.8, 1.2) * b["adv"])
    entropy = -(mx.exp(logs) * logs * b["option_mask"]).sum(-1)
    copy_ = (mx.exp(b["wanted"]) * (b["wanted"] - logs) * b["option_mask"]).sum(-1)
    each = policy + 0.25 * model.value_loss(value, b["returns"]) + 0.25 * cm.bce_with_logits(win, b["win_returns"]) - b["keep_open"] * entropy + b["guided"] * copy_
    return (each * b["keep"]).sum()


class Learner(Follower):
    """follow.Follower (gradients added up over the pieces, clipped to 1, AdamW) with the losses above."""

    def __init__(self, model, weights, m, v, t):
        import follow
        kept, follow.losses = follow.losses, losses  # Follower builds its compiled step from follow.losses
        try:
            super().__init__(model, weights, m, v, t)
        finally:
            follow.losses = kept


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", type=Path, default=LAB / "runs" / "follow-cards" / "latest.pt", help="the model to begin with (only if there is no save yet)")
    p.add_argument("--teacher", type=Path, required=True, help="regent's model, to be guided by at first")
    p.add_argument("--tag", default="")
    p.add_argument("--workers", type=int, default=64)
    p.add_argument("--decisions", type=int, default=131072, help="per round")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--minibatch", type=int, default=8192)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--budget", type=int, default=4000)
    p.add_argument("--lam", type=float, default=0.99)
    p.add_argument("--entropy-fight", type=float, default=0.006)
    p.add_argument("--entropy-run", type=float, default=0.03)
    p.add_argument("--average", type=float, default=0.05)
    p.add_argument("--guide", type=float, default=0.5)
    p.add_argument("--guide-minutes", type=float, default=60)
    p.add_argument("--test-minutes", type=float, default=60)
    p.add_argument("--test-runs", type=int, default=480)
    p.add_argument("--test-first", action="store_true", help="test before the first round even when going on from a save")
    p.add_argument("--minutes", type=float, default=0, help="0: until STOP")
    args = p.parse_args()

    folder = LAB / "runs" / f"selfplay-cards{args.tag}"
    folder.mkdir(parents=True, exist_ok=True)
    stop, saved = folder / "STOP", folder / "latest.pt"
    stop.unlink(missing_ok=True)
    guide, info = teacher(args.teacher)
    net, opt = shell(info)
    step = decisions = rounds = 0
    spent = 0.0
    old = torch.load(saved if saved.exists() else args.start, map_location="cpu", weights_only=True)
    net.load_state_dict(old["net"])
    if saved.exists():
        opt.load_state_dict(old["opt"])
        step, decisions, spent, rounds = old["step"], old["decisions"], old["seconds"], old.get("rounds", 0)
    learner = Learner(cm.Cards(info), *from_save(net, opt))
    steady = {k: v for k, v in learner.w.items()}
    if saved.exists() and "steady" in old:
        steady = {k: mx.array(v.float().numpy()) for k, v in old["steady"].items()}
    print(f"self-play in MLX: {decisions:,} decisions so far; started from {saved if saved.exists() else args.start}", flush=True)

    actor = Actor(args.workers, info)
    brain = MlxBrain(None, info, weights=learner.w)
    actor.net = brain
    workers = Workers(args.workers, f"selfplay{args.tag}-", True, actor)
    log = open(folder / "log.jsonl", "a")
    problems, began = {}, time.time()
    best = json.loads((folder / "best.json").read_text()) if (folder / "best.json").exists() else dict(win=-1.0)

    def save():
        to_save(learner, net, opt)
        state = net.state_dict()
        steady_net = copy.deepcopy(net)
        cm.to_torch(steady, steady_net)
        new = folder / "latest.tmp"
        torch.save(dict(net=state, steady=steady_net.state_dict(), opt=opt.state_dict(), info=info, step=step, decisions=decisions, seconds=spent, rounds=rounds), new)
        new.replace(saved)

    def test(kind):
        brain.load(steady)
        t = time.time()
        runs, _ = workers.test(0, 10, 900_000_000, args.test_runs)
        brain.load(learner.w)
        line = dict(kind=kind, at=time.strftime("%Y-%m-%d %H:%M"), minutes=round(spent / 60, 1), decisions=decisions, **score(runs))
        print("  test " + show(f"ascension 10, {kind}", line), f"({(time.time() - t) / 60:.1f} min)", flush=True)
        with open(folder / "tests.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")
        if line["win"] > best["win"]:  # keep the best-scoring model (the tested one is the file's "steady", or the start's net)
            shutil.copyfile(saved if saved.exists() else args.start, folder / "best.tmp")
            (folder / "best.tmp").replace(folder / "best.pt")
            best.update(win=line["win"], kind=kind, at=line["at"], decisions=decisions)
            (folder / "best.json").write_text(json.dumps(best) + "\n")
            print(f"  new best: {line['win']:.1%}, kept in best.pt", flush=True)

    try:
        if rounds == 0 or args.test_first:
            test("start" if rounds == 0 else f"go on at {decisions / 1e6:,.1f} M, lr {args.lr:g}")
        last_save = last_test = time.time()
        share = args.decisions // args.workers
        rng = np.random.default_rng()
        while not stop.exists() and not (0 < args.minutes * 60 <= spent):
            t0, asked, batches = time.time(), actor.answered, actor.batches
            parts = workers.each(lambda i, w: w.collect(share, 1 + i * 25_000_000 % 800_000_000 + workers.restarts * 997 + i // 32 * 5_000_000, 10, args.lam))
            t1 = time.time()
            if actor.problem:
                raise actor.problem
            data = Data([q[0] for q in parts], info, "cpu")
            guided = args.guide * max(0.0, 1 - spent / 60 / max(1e-6, args.guide_minutes))
            r = Round(data, info, guide, args.budget, args, guided)
            loss = 0.0
            for _ in range(args.epochs):
                for at in np.array_split(rng.permutation(r.n), max(1, round(r.n / args.minibatch))):
                    loss, _ = learner.step(r.pieces(at), len(at), args.lr * min(1, (step + 1) / 100))
                    step += 1
            if not np.isfinite(loss):
                raise SystemExit("The learning broke down (not a number). Stopped without saving; the last good save is untouched.")
            steady = {k: steady[k] + args.average * (learner.w[k] - steady[k]) for k in steady}
            mx.eval(steady)
            brain.load(learner.w)  # the games go on with the model just learned
            t2 = time.time()
            rounds, decisions, spent = rounds + 1, decisions + data.n, spent + t2 - t0
            runs = np.concatenate([q[1] for q in parts])
            for q in parts:
                for k, v in q[2]["problems"].items():
                    problems[k] = problems.get(k, 0) + v
            line = dict(round=rounds, minutes=round(spent / 60, 2), decisions=decisions, play=round(t1 - t0, 1), learn=round(t2 - t1, 1), guided=round(guided, 3),
                        loss=round(float(loss), 4), batch=round((actor.answered - asked) / max(1, actor.batches - batches), 1), broken=sum(problems.values()), **(score(runs) if len(runs) else {}))
            log.write(json.dumps(line) + "\n")
            log.flush()
            print(f"round {rounds}: {decisions:,} decisions, {data.n / (t2 - t0):,.0f}/s (play {line['play']}s, {line['batch']} at once; learn {line['learn']}s), "
                  f"won {line.get('win', 0):.1%}, floor {line.get('floor', 0):.1f}, guided {guided:.2f}", flush=True)
            if time.time() - last_save > 600:
                save()
                last_save = time.time()
            if time.time() - last_test > args.test_minutes * 60:
                save()
                test(f"after {decisions / 1e6:,.1f} M")
                last_test = time.time()
        save()
        print(f"saved after {decisions:,} decisions; problems {problems}", flush=True)
    finally:
        workers.stop()
        actor.stop()


if __name__ == "__main__":
    main()
