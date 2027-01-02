"""The bigger design (card by card) learning from its own games on a Mac: the games ask the graphics chip (actor.py), which
answers in MLX (brain_mlx.py), and the learning is in MLX too (PPO, as designs.py learn). About ten times as fast as
designs.py train on a Mac, whose learning in PyTorch manages about 450 decisions a second.

    python training/mac/selfplay.py --start lab/runs/follow-cards/latest.pt --teacher lab/runs/regent-recorded/lessons/teacher.pt

    python training/mac/selfplay.py --teacher FILE --helpers   other PCs with a graphics card play along (helper.py): their games
                                                               come first, this Mac plays only what is missing for a round, and
                                                               so learns for most of its time
    python training/mac/selfplay.py --teacher FILE --check     one learning step compared with PyTorch's, on recorded games
    python training/mac/selfplay.py --teacher FILE --open-cards 0.003 --open-shops 0.003 --open-events 0.001
                                                               at card rewards, in shops, at events and relic choices no offered
                                                               option's chance may sink to never: the less likely one is, the
                                                               harder it is pushed back up (each off unless given; log.jsonl
                                                               then says open_cards and so on in every line. The save does not
                                                               remember them: give them again at every start)

Runs until a file STOP in lab/runs/selfplay-cards; saves every 10 minutes (as PyTorch, the format of designs.py) and goes on
from the save; tests at Ascension 10 every hour with the averaged model, on the same 480 runs as train.py, and keeps the
best-scoring save as best.pt (its "steady" model is the one tested; best.json says how well it did).
For the first --guide-minutes it is also pulled towards the teacher's choices, less and less (as designs.py train).
A new training takes the averaged model of its --start file if it has one: that is the one its tests played.

log.jsonl has one line a round. win, floor and so on count every practice run that ended, one in five of them below
Ascension 10; a10_win, a10_floor and a10_runs count those at Ascension 10 alone. fight_fit and run_fit say how much of what
the runs brought the model had expected (1: all of it). fight_kl and run_kl compare with the chances the games were played
with, so with helpers they mostly show how old the helpers' games are. habits.jsonl has one line an hour: what the tested
model would choose in the practice games (training/habits.py shows it). tests.jsonl also has, under "slow", the same test
runs played by a second, slower average of the model (--average-slow); best.pt goes by the first.

    python training/mac/selfplay.py --teacher FILE --guide-with start --guide 0.1 --guide-least 0.1
                                                               pulled, lastingly, towards the choices of the model it started
                                                               from: its own games tell it little per round, and without
                                                               a hold each round's learning mostly shakes what it can do"""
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
from habits import OPEN, Tally, open_weights  # noqa: E402
from hub import Hub, fingerprint  # noqa: E402
from regroup import COUNT_STEP, LENGTH_STEP, up  # noqa: E402
from train import COL, VOCABULARY, Data, score, show  # noqa: E402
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
        # Asked only if a switch is on: with all off, a model whose lists habits.py does not know must still train as before.
        spread = open_weights(self.flat["option_kinds"], self.counts[:, 5], fight, info, opened(args)) if opened(args) else np.zeros(data.n, np.float32)
        self.each |= dict(actions=data.flat["actions"].numpy().astype(np.int32), log_probs=data.flat["log_probs"].numpy(), adv=adv.astype(np.float32), fight=fight.astype(np.float32),
                          keep_open=np.where(fight, args.entropy_fight, args.entropy_run).astype(np.float32), guided=np.full(data.n, guided, np.float32),
                          spread=spread)


def opened(args):
    """--open-cards and the like that are switched on, by their names in habits.OPEN; refuses a weight that cannot be one."""
    out = {name: getattr(args, f"open_{name}") for name in OPEN}
    if not all(0 <= w <= 1 for w in out.values()):
        raise SystemExit("--open-cards, --open-shops and --open-events take a weight from 0 (off) to 1; SpireNet uses 0.003, 0.003 and 0.001")
    return {name: w for name, w in out.items() if w}


NOTES = ("fight_kl", "run_kl", "fight_entropy", "run_entropy")  # as designs.learn reports them; each averaged over its decisions.
# The kl is taken before a minibatch's own step, against the chances its games were played with: a helper's games are a round
# or two old, so with helpers it shows their age more than this round's learning.


def losses(model, w, b, slots):
    """designs.py learn for one piece, summed: the clipped policy step, value and win, open choices, and while guided the teacher
    (or, with --guide-with start, the model the training started from: b["wanted"] holds whichever it is). With --open-cards,
    --open-shops or --open-events, at those decisions also how far the chances are from even ones (the mean of -log chance
    over the options): it grows without bound as any option's chance goes to zero, so nothing offered is ever given up for good.
    With it, for NOTES: how far the choices moved from those the games were played with, and how open they are, summed for
    fights and for the choices between them, and how many decisions each sum covers."""
    scores, value, win = model(w, b, slots)
    logs = cm.log_softmax(scores)
    new = mx.take_along_axis(logs, b["actions"][:, None], axis=1)[:, 0]
    moved = new - b["log_probs"]
    ratio = mx.exp(moved)
    policy = -mx.minimum(ratio * b["adv"], mx.clip(ratio, 0.8, 1.2) * b["adv"])
    entropy = -(mx.exp(logs) * logs * b["option_mask"]).sum(-1)
    copy_ = (mx.exp(b["wanted"]) * (b["wanted"] - logs) * b["option_mask"]).sum(-1)
    uneven = -(logs * b["option_mask"]).sum(-1) / mx.maximum(b["option_mask"].sum(-1), 1)
    each = (policy + 0.25 * model.value_loss(value, b["returns"]) + 0.25 * cm.bce_with_logits(win, b["win_returns"]) - b["keep_open"] * entropy + b["guided"] * copy_
            + b["spread"] * uneven)
    kl, fight, run = ratio - 1 - moved, b["fight"] * b["keep"], (1 - b["fight"]) * b["keep"]
    notes = mx.stack([(kl * fight).sum(), (kl * run).sum(), (entropy * fight).sum(), (entropy * run).sum(), fight.sum(), run.sum()])
    return (each * b["keep"]).sum(), mx.stop_gradient(notes)


def chances(model, w, lessons):
    """What a model with fixed weights would choose in every decision of a round: its log-chances for every option, flat like
    follow.wanted gives the teacher's. For --guide-with start, where that model is the one this training started from."""
    out = np.zeros(len(lessons.flat["option_kinds"]), np.float32)
    order, start = np.argsort(-lessons.length, kind="stable"), 0
    while start < len(order):  # pieces as Lessons.pieces cuts them, so the compiled layers are reused
        count = max(COUNT_STEP, lessons.budget // up(int(lessons.length[order[start]]), LENGTH_STEP) // COUNT_STEP * COUNT_STEP)
        rows = order[start:start + count]
        b, slots = lessons.take(rows)
        logs = np.array(cm.log_softmax(model(w, b, slots)[0]))[:len(rows)]
        mask = np.array(b["option_mask"])[:len(rows)] > 0
        spots = lessons.starts[rows, 5:6] + np.arange(mask.shape[1])
        out[spots[mask]] = logs[mask]
        start += count
    return out


def fit(data):
    """How much of what the runs brought the model had expected, for fight moves and for the choices between fights: 1 minus
    the spread of what was left unexplained (the advantages) over the spread of the returns."""
    out, fight = {}, data.fight.numpy()
    for name, group in (("fight_fit", fight), ("run_fit", ~fight)):
        if group.sum() > 1:
            out[name] = round(float(1 - data.flat["advantages"].numpy()[group].var() / max(1e-9, data.flat["returns"].numpy()[group].var())), 3)
    return out


class Learner(Follower):
    """follow.Follower (gradients added up over the pieces, clipped to 1, AdamW) with the losses above."""

    def __init__(self, model, weights, m, v, t):
        super().__init__(model, weights, m, v, t, rule=losses)


def check(args):
    """One learning step on the same recorded decisions, from the same model, in PyTorch (32-bit on the processor, written out
    as designs.learn does it) and with the Learner above. Nothing is saved. Ends with an error if they disagree."""
    import torch.nn.functional as F
    guide, info = teacher(args.teacher)
    old = torch.load(args.start, map_location="cpu", weights_only=True)
    path = sorted(args.lessons.glob("games_*.npz"))[-1]
    with np.load(path) as f:
        part = {k: f[k].astype(np.float32) if f[k].dtype == np.float16 else f[k].astype(np.int32) if f[k].dtype == np.int16 else f[k] for k in f.files}
    data = Data([part], info, "cpu")
    at = np.random.default_rng(1).permutation(data.n)[:512]
    print(f"one step on {len(at)} decisions of {path.name}, model {args.start}, lr {args.lr:g}"
          + "".join(f", --open-{name} {w:g} at {int((open_weights(data.flat['option_kinds'].numpy(), data.counts[:, 5].numpy(), data.fight.numpy(), info, {name: w})[at] > 0).sum())} decisions"
                    for name, w in opened(args).items()))
    worst = 0.0

    def start():
        # With the optimiser's memory of the save, as in the middle of a training: a fresh one takes a first step that
        # depends on little more than each gradient's sign, which tells less. A copy each time: PyTorch may keep the saved tensors.
        net, opt = shell(info)
        mine = copy.deepcopy(old)
        net.load_state_dict(mine["net"])
        if "opt" in mine:
            opt.load_state_dict(mine["opt"])
        for group in opt.param_groups:
            group["lr"] = args.lr
        return net, opt

    for guided in (0.0, 0.3):
        r = Round(data, info, guide, args.budget, args, guided)
        net, opt = start()
        before = {k: v.detach().clone() for k, v in net.state_dict().items()}
        total, adv, wanted, sums = 0.0, torch.from_numpy(r.each["adv"]), torch.from_numpy(r.flat["wanted"]), np.zeros(6)
        spread = torch.from_numpy(r.each["spread"])
        for rows in torch.from_numpy(at[np.argsort(-r.length[at], kind="stable")]).split(64):
            b, fight = data.take(rows), data.fight[rows]
            scores, value, win = net(b)
            logs = torch.log_softmax(scores.float(), -1)
            moved = logs.gather(1, b["actions"].unsqueeze(1)).squeeze(1) - b["log_probs"]
            ratio, a = moved.exp(), adv[rows]
            entropy = -(logs.exp() * logs * b["option_mask"]).sum(-1)
            mask = b["option_mask"] > 0
            aim = torch.zeros_like(logs)
            aim[mask] = wanted[(data.starts[rows, 5:6] + torch.arange(mask.shape[1]))[mask]]
            copied = (aim.exp() * (aim - logs) * b["option_mask"]).sum(-1)
            loss = (-torch.min(ratio * a, ratio.clamp(0.8, 1.2) * a) + 0.25 * net.value_loss(value, b["returns"])
                    + 0.25 * F.binary_cross_entropy_with_logits(win, b["win_returns"].clamp(0, 1), reduction="none")
                    - torch.where(fight, args.entropy_fight, args.entropy_run) * entropy + guided * copied
                    - spread[rows] * (logs * b["option_mask"]).sum(-1) / b["option_mask"].sum(-1).clamp(min=1))
            (loss.sum() / len(at)).backward()
            total += loss.sum().item() / len(at)
            kl, f = (ratio - 1 - moved).detach(), fight.float()
            sums += [float((kl * f).sum()), float((kl * (1 - f)).sum()), float((entropy.detach() * f).sum()), float((entropy.detach() * (1 - f)).sum()), float(f.sum()), float((1 - f).sum())]
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0).item()
        opt.step()
        ref = {k: v.detach() - before[k] for k, v in net.state_dict().items()}
        size = np.sqrt(sum(float((v.double() ** 2).sum()) for v in ref.values()))
        print(f"  guided {guided}: PyTorch 32-bit on the processor (yardstick): loss {total:.6f}, gradient norm {norm:.5f}")
        # 32-bit must agree almost exactly (it does to about 0.001%); the optimiser's memory damps an error in the gradient about
        # tenfold on its way into the step, so a looser limit would let a wrong entropy weight through. bf16 only rounds more.
        for label, fast, where, most in (("MLX 32-bit on the processor", False, mx.cpu, 0.001), ("MLX bf16 on the graphics chip (as used)", True, mx.gpu, 0.1)):
            mx.set_default_device(where)

            def step(lessons):
                net2, opt2 = start()
                learner = Learner(cm.Cards(info, fast=fast), *from_save(net2, opt2))
                ours, n2 = learner.step(lessons.pieces(at), len(at), args.lr)
                to_save(learner, net2, opt2)
                moved = {k: net2.state_dict()[k].double() - before[k].double() for k in ref}
                return ours, n2, learner.notes, moved

            ours, n2, notes, moved = step(r)
            gap = np.sqrt(sum(float(((moved[k] - ref[k].double()) ** 2).sum()) for k in ref)) / size
            noted = float(np.abs(notes - sums).max() / np.abs(sums).max())
            print(f"    {label}: loss {ours:.6f}, gradient norm {n2:.5f}; step off by {gap:.3%}, the round's notes by {noted:.3%}")
            worst = max(worst, gap / most, abs(ours - total) / abs(total) / most, abs(n2 - norm) / max(norm, 1e-9) / most, noted / most)
            if guided == 0 and not fast:  # the main loop does not ask the teacher then: that must be the very same step
                bare = step(Round(data, info, None, args.budget, args, 0.0))[3]
                apart = max(float((bare[k] - moved[k]).abs().max()) for k in ref)
                print(f"    the same without asking the teacher: weights differ by at most {apart:.1e}")
                worst = max(worst, apart / 1e-9)
    mx.set_default_device(mx.gpu)
    if worst > 1:
        raise SystemExit("The learning step does not match designs.learn.")
    print("the learning step matches designs.learn")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", type=Path, default=LAB / "runs" / "follow-cards" / "latest.pt", help="the model to begin with (only if there is no save yet)")
    p.add_argument("--teacher", type=Path, required=True, help="regent's model, to be guided by at first (with --guide-with start it only tells what the game holds)")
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
    p.add_argument("--open-cards", type=float, default=0, help="at card rewards: this much weight on keeping every offered option's chance away from zero (the mean of "
                   "-log chance over the options, SpireNet's uniform_kl; it uses 0.003), so a card the model gave up on is still tried now and then; 0: off")
    p.add_argument("--open-shops", type=float, default=0, help="the same in shops (SpireNet: 0.003); 0: off")
    p.add_argument("--open-events", type=float, default=0, help="the same at events and relic choices, so also for the relics an event offers (SpireNet: 0.001); 0: off")
    p.add_argument("--average", type=float, default=0.05)
    p.add_argument("--average-slow", type=float, default=0.005, help="a second, slower average of the model, tested beside the first to see which plays better; 0: none")
    p.add_argument("--guide", type=float, default=0.5)
    p.add_argument("--guide-minutes", type=float, default=60)
    p.add_argument("--guide-least", type=float, default=0, help="the guiding never falls below this: a small lasting pull keeps what the model already does well")
    p.add_argument("--guide-with", choices=["teacher", "start"], default="teacher",
                   help="what guides: the teacher's choices, or those of the model this training started from (kept as anchor.pt in the run's folder)")
    p.add_argument("--test-minutes", type=float, default=60)
    p.add_argument("--test-runs", type=int, default=480)
    p.add_argument("--test-first", action="store_true", help="test before the first round even when going on from a save")
    p.add_argument("--minutes", type=float, default=0, help="0: until STOP")
    p.add_argument("--cache-gb", type=float, default=8, help="the most memory of the graphics chip that MLX keeps to use again (cards_mlx.cap_cache)")
    p.add_argument("--gather-ms", type=float, default=0, help="wait at most this long for the games answered last to ask again, so more are answered together; 0: off")
    p.add_argument("--helpers", action="store_true", help="let other PCs play along (helper.py); any number, coming and going as they like")
    p.add_argument("--hub", type=Path, help="another settings file than lab/hub.json, to try something beside a running training")
    p.add_argument("--check", action="store_true", help="compare one learning step with PyTorch's on recorded games, then end")
    p.add_argument("--lessons", type=Path, default=LAB / "runs" / "regent-recorded" / "lessons", help="for --check: a folder with games_*.npz")
    args = p.parse_args()
    opened(args)  # refuses a weight that cannot be one, before anything starts
    cm.cap_cache(args.cache_gb)
    if args.check:
        return check(args)

    folder = LAB / "runs" / f"selfplay-cards{args.tag}"
    folder.mkdir(parents=True, exist_ok=True)
    stop, saved = folder / "STOP", folder / "latest.pt"
    stop.unlink(missing_ok=True)
    guide, info = teacher(args.teacher)
    net, opt = shell(info)
    step = decisions = rounds = 0
    spent = 0.0
    old = torch.load(saved if saved.exists() else args.start, map_location="cpu", weights_only=True)
    if different := [k for k in VOCABULARY if old["info"][k] != info[k]]:
        raise SystemExit(f"{saved if saved.exists() else args.start} was made for other lists than the teacher's ({', '.join(different)}).")
    # Going on: the newest weights. A new training: the start file's averaged ones if it has them, which its tests played.
    net.load_state_dict(old["net"] if saved.exists() else old.get("steady", old["net"]))
    if saved.exists():
        opt.load_state_dict(old["opt"])
        step, decisions, spent, rounds = old["step"], old["decisions"], old["seconds"], old.get("rounds", 0)
    came = rounds  # so that the practice runs after a start are not those after the last one
    anchor, kept = None, folder / "anchor.pt"
    if args.guide_with != "start" and saved.exists() and kept.exists():
        raise SystemExit(f"This training is pulled towards the model it started from ({kept}): go on with --guide-with start.")
    if args.guide_with == "start":  # the weights it started from, kept once and for all: going on from a save must not move them
        if not saved.exists():  # a new start, also after one that ended before its first save
            torch.save(dict(net=net.state_dict(), info=info), folder / "anchor.tmp")
            (folder / "anchor.tmp").replace(kept)
        elif not kept.exists():
            raise SystemExit(f"{kept} is missing: this training was not started with --guide-with start.")
        first = copy.deepcopy(net)
        first.load_state_dict(torch.load(kept, map_location="cpu", weights_only=True)["net"])
        anchor = (cm.Cards(info, compile_stack=True), cm.from_torch(first))
    learner = Learner(cm.Cards(info), *from_save(net, opt))
    steady = {k: v for k, v in learner.w.items()}
    if saved.exists() and "steady" in old:
        steady = {k: mx.array(v.float().numpy()) for k, v in old["steady"].items()}
    slow = {k: mx.array(v.float().numpy()) for k, v in old["slow"].items()} if saved.exists() and "slow" in old else dict(steady)
    print(f"self-play in MLX: {decisions:,} decisions so far; started from {saved if saved.exists() else args.start}", flush=True)
    if opened(args):
        print("every offered option is kept from never being chosen: " + ", ".join(f"--open-{name} {w:g}" for name, w in opened(args).items()), flush=True)

    actor = Actor(args.workers, info)
    brain = MlxBrain(None, info, weights=learner.w)
    actor.net, actor.gather = brain, args.gather_ms / 1000
    workers = Workers(args.workers, f"selfplay{args.tag}-", True, actor)
    if different := [k for k in VOCABULARY if workers.info[k] != info[k]]:
        workers.stop()
        actor.stop()
        raise SystemExit(f"The game copies' lists differ from those the model was made for ({', '.join(different)}): the game or lab/SimHostGpu changed since.")
    log = open(folder / "log.jsonl", "a")
    probe, tally = cm.Cards(info, compile_stack=True), Tally()  # for habits.jsonl
    problems, began = {}, time.time()
    hub = Hub(args.hub or LAB / "hub.json", LAB, info) if args.helpers else None
    rules = fingerprint(LAB, "cards") if hub else None
    if hub:
        hub.keep = 4 * args.decisions  # a round takes --decisions; more only fills memory while a test runs
    names = [name for name, _ in net.named_parameters()]

    def offer():
        """The model for the helpers, as one row of numbers in the order of PyTorch's weights (helper.py's Table.load).
        Its version is the number of rounds learned so far."""
        if hub:
            hub.offer(rounds, "cards", np.concatenate([np.array(learner.w[name], dtype=np.float32).ravel() for name in names]), 10, args.lam, rules)

    def helped():
        """The helpers' games for this round: the newest, as many as a round takes. More than this Mac can learn from are left out.
        The newest model was offered a moment ago, so nearly all were played with the one before it. Those of the model before
        that are taken as well: what a helper was still playing and collecting when the model changed arrives only now, and is
        about two deliveries a helper each round. Every decision carries the chances it was chosen with, so learning from it stays sound."""
        games = hub.take(rounds - 2, rounds) if hub else []
        count = sum(len(g[0]["actions"]) for g in games)
        while games and count - len(games[0][0]["actions"]) >= args.decisions:
            count -= len(games.pop(0)[0]["actions"])
        return games, count
    best = json.loads((folder / "best.json").read_text()) if (folder / "best.json").exists() else dict(win=-1.0)

    def save():
        to_save(learner, net, opt)
        state = net.state_dict()
        steady_net = copy.deepcopy(net)
        cm.to_torch(steady, steady_net)
        slow_net = copy.deepcopy(net)
        cm.to_torch(slow, slow_net)
        new = folder / "latest.tmp"
        torch.save(dict(net=state, steady=steady_net.state_dict(), slow=slow_net.state_dict(), opt=opt.state_dict(), info=info, step=step, decisions=decisions,
                        seconds=spent, rounds=rounds), new)
        new.replace(saved)

    def test(kind):
        brain.load(steady)
        t = time.time()
        runs, _ = workers.test(0, 10, 900_000_000, args.test_runs)
        line = dict(kind=kind, at=time.strftime("%Y-%m-%d %H:%M"), minutes=round(spent / 60, 1), decisions=decisions, **score(runs))
        print("  test " + show(f"ascension 10, {kind}", line), f"({(time.time() - t) / 60:.1f} min)", flush=True)
        if args.average_slow and rounds:  # the same runs by the slower average; before the first round the two are one model
            brain.load(slow)
            line["slow"] = score(workers.test(0, 10, 900_000_000, args.test_runs)[0])
            print("  test " + show("the slower average", line["slow"]), flush=True)
        brain.load(learner.w)
        with open(folder / "tests.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")
        if line["win"] > best["win"]:  # keep the best-scoring model (the tested one is the file's "steady", or the start's net)
            shutil.copyfile(saved if saved.exists() else args.start, folder / "best.tmp")
            (folder / "best.tmp").replace(folder / "best.pt")
            best.update(win=line["win"], kind=kind, at=line["at"], decisions=decisions)
            (folder / "best.json").write_text(json.dumps(best) + "\n")
            print(f"  new best: {line['win']:.1%}, kept in best.pt", flush=True)

    def habits(r, write):
        """What the tested model would choose in this round's games, added to the hour's sums; write: the hour is over.
        r None: only write what was summed. It only watches, so whatever goes wrong here must not end the training."""
        try:
            if r is not None:
                tally.add(r.flat, r.counts, r.starts, r.each["fight"] > 0, chances(probe, steady, r), info)
            if write and tally.passes:
                with open(folder / "habits.jsonl", "a") as f:
                    f.write(json.dumps(dict(at=time.strftime("%Y-%m-%d %H:%M"), decisions=decisions, rounds=rounds, **tally.line())) + "\n")
                tally.__init__()
        except Exception as e:
            print(f"  habits.jsonl: left out this time ({type(e).__name__}: {e})", flush=True)

    try:
        offer()  # the helpers play from the start, also during the test
        if rounds == 0 or args.test_first:
            test("start" if rounds == 0 else f"go on at {decisions / 1e6:,.1f} M, lr {args.lr:g}")
        last_save = last_test = time.time()
        rng = np.random.default_rng()
        while not stop.exists() and not (0 < args.minutes * 60 <= spent):
            t0, asked, batches = time.time(), actor.answered, actor.batches
            others, had = helped()
            # What the helpers did not deliver is played here. A small rest is not worth a start of all game copies.
            share = (args.decisions - had) // args.workers if args.decisions - had >= args.decisions // 8 else 0
            parts = workers.each(lambda i, w: w.collect(share, 1 + i * 25_000_000 % 800_000_000 + came * 2000 % 5_000_000 + workers.restarts * 997 + i // 32 * 5_000_000, 10, args.lam)) if share else []
            t1 = time.time()
            if actor.problem:
                raise actor.problem
            data = Data([q[0] for q in parts] + [g[0] for g in others], info, "cpu")
            guided = max(args.guide_least, args.guide * max(0.0, 1 - spent / 60 / max(1e-6, args.guide_minutes)))
            r = Round(data, info, guide if guided > 0 and not anchor else None, args.budget, args, guided)  # the teacher is asked only if it guides
            if anchor and guided > 0:
                r.flat["wanted"] = chances(*anchor, r)
            losses_, noted = [], np.zeros(6)
            for _ in range(args.epochs):
                for at in np.array_split(rng.permutation(r.n), max(1, round(r.n / args.minibatch))):
                    losses_.append(float(learner.step(r.pieces(at), len(at), args.lr * min(1, (step + 1) / 100))[0]))
                    noted += learner.notes
                    step += 1
            loss = float(np.mean(losses_))  # a broken number in any minibatch breaks the mean too
            noted = {name: round(float(noted[i] / max(1.0, noted[4 + i % 2])), 4) for i, name in enumerate(NOTES)}
            if not np.isfinite(loss):
                raise SystemExit("The learning broke down (not a number). Stopped without saving; the last good save is untouched.")
            steady = {k: steady[k] + args.average * (learner.w[k] - steady[k]) for k in steady}
            slow = {k: slow[k] + args.average_slow * (learner.w[k] - slow[k]) for k in slow}
            mx.eval(steady, slow)
            brain.load(learner.w)  # the games go on with the model just learned
            t2 = time.time()
            rounds, decisions, spent = rounds + 1, decisions + data.n, spent + t2 - t0
            offer()
            runs = np.concatenate([q[1] for q in parts] + [g[1] for g in others])
            for note in [q[2] for q in parts] + [n for g in others for n in g[2]]:
                for k, v in note["problems"].items():
                    problems[k] = problems.get(k, 0) + v
            top = runs[runs[:, COL["ascension"]] == 10] if len(runs) else runs
            line = dict(round=rounds, minutes=round(spent / 60, 2), decisions=decisions, play=round(t1 - t0, 1), learn=round(t2 - t1, 1), guided=round(guided, 3),
                        loss=round(float(loss), 4), batch=round((actor.answered - asked) / max(1, actor.batches - batches), 1), broken=sum(problems.values()),
                        memory_gb=round((mx.get_active_memory() + mx.get_cache_memory()) / 2 ** 30, 1), **noted, **fit(data), **(score(runs) if len(runs) else {}),
                        **({f"a10_{k}": v for k, v in score(top).items() if k in ("runs", "win", "act1", "act2", "floor")} if len(top) else {}))
            line |= {f"open_{name}": w for name, w in opened(args).items()}
            if hub:
                line |= dict(helped=had, helpers=hub.status())
            log.write(json.dumps(line) + "\n")
            log.flush()
            print(f"round {rounds}: {decisions:,} decisions, {data.n / (t2 - t0):,.0f}/s (play {line['play']}s, {line['batch']} at once; learn {line['learn']}s), "
                  f"won {line.get('win', 0):.1%} (Ascension 10: {line.get('a10_win', 0):.1%}), floor {line.get('floor', 0):.1f}, guided {guided:.2f}, "
                  f"kl {noted['fight_kl']:.3f}/{noted['run_kl']:.3f}, entropy {noted['fight_entropy']:.2f}/{noted['run_entropy']:.2f}"
                  + (f", from helpers {had:,}" if hub else ""), flush=True)
            hour = time.time() - last_test > args.test_minutes * 60
            if rounds == came + 1 or hour or time.time() - last_save > 600:
                habits(r, rounds == came + 1 or hour)  # a first line straight away, then one with every test
                save()
                last_save = time.time()
            if hour:
                test(f"after {decisions / 1e6:,.1f} M")
                last_test = time.time()
        save()
        habits(None, True)  # what was summed since the last line
        print(f"saved after {decisions:,} decisions; problems {problems}", flush=True)
    finally:
        workers.stop()
        actor.stop()


if __name__ == "__main__":
    main()
