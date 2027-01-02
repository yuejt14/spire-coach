"""Compares the two designs in nets.py. Both get the same lessons, the same settings and the same time.
  designs.py check                       do the player and the learner see the same, and does the order of a pile really not matter?
  designs.py teach <design> [--epochs]   learn from the games in lab/lessons (made by record.py), judged on games kept aside
  designs.py follow <design> --lessons lab/runs/RUN/lessons --teacher lab/runs/RUN/latest.pt
                                         learn without end from the games a running training keeps (train.py --lessons)
  designs.py train <design> --minutes N  go on by playing, first still guided by the teacher
  designs.py train cards --minutes 0 --start lab/runs/follow-cards/latest.pt --teacher FILE --workers 64
                                         without end (until a STOP file), saving every 10 minutes and going on from the save,
                                         with an A10 test every --test-minutes; on a Mac the graphics chip answers in MLX
  designs.py train cards --minutes 0 --start FILE --guide 0 --no-heal 0.5 --tag=-rest
                                         an experiment: in practice, healing is not offered at half of the rest sites while there is
                                         something else to do there. Tests are played by the game's own rules. With --guide 0 no
                                         teacher is needed. SIM_BUILD=-rest takes the game copies from lab/SimHostGpu-rest (worker.py)"""
import argparse
import copy
import ctypes
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import RunNet
from nets import DESIGNS, size
from habits import OPEN, open_weights
from train import VOCABULARY, Data, best_device, settle, score, show
from worker import LAB, Workers

LESSONS = LAB / "lessons"
TEACHER = LESSONS / "teacher.pt"
DEVICE = best_device()
# Pieces of a batch: on a Mac smaller pieces are much quicker (measured with training/speed.py); NVIDIA keeps the size it was tuned for.
SHARE = {"cuda": 1}.get(DEVICE, 8)


def shuffled(n):
    """0..n-1 in random order; NVIDIA draws it as before, a Mac on the processor."""
    return torch.randperm(n, device=DEVICE) if DEVICE == "cuda" else torch.randperm(n).to(DEVICE)


def teacher():
    old = torch.load(TEACHER, map_location=DEVICE, weights_only=True)
    net = RunNet(old["info"]).to(DEVICE).eval()
    net.load_state_dict(old["net"])
    return net, old["info"]


def load(path, info):
    with np.load(path) as f:
        part = {k: f[k].astype(np.float32) if f[k].dtype == np.float16 else f[k].astype(np.int32) if f[k].dtype == np.int16 else f[k] for k in f.files}
    return Data([part], info, DEVICE)


def pieces(data, at, budget):
    """Cuts a batch into pieces of similar size, so little time goes into padding."""
    counts = data.counts[at]
    tokens = 1 + counts[:, :3].sum(1) + counts[:, 4:7].sum(1)
    order = torch.argsort(tokens, descending=True)
    at, tokens = at[order], tokens[order].tolist()
    start = 0
    while start < len(at):
        end = min(len(at), start + max(1, budget // tokens[start]))
        yield at[start:end]
        start = end


def losses(net, b, guide=None):
    """Everything both kinds of learning need, one number per decision."""
    with torch.autocast(DEVICE, torch.bfloat16):
        scores, value, win = net(b)
    logs = torch.log_softmax(scores, -1)
    out = dict(logs=logs, value=net.value_loss(value, b["returns"]), win=F.binary_cross_entropy_with_logits(win, b["win_returns"].clamp(0, 1), reduction="none"),
               entropy=-(logs.exp() * logs * b["option_mask"]).sum(-1), guess=value, chance=win)
    if guide is not None:
        with torch.no_grad(), torch.autocast(DEVICE, torch.bfloat16):
            wanted = torch.log_softmax(guide(b)[0].float(), -1)
        out["copy"] = (wanted.exp() * (wanted - logs) * b["option_mask"]).sum(-1)  # how far from the teacher's choice
        out["same"] = (wanted.argmax(-1) == logs.argmax(-1)).float()
    return out


def fresh(design, info):
    torch.manual_seed(1)
    net = DESIGNS[design](info).to(DEVICE)
    decay = [p for p in net.parameters() if p.dim() > 1]
    return net, torch.optim.AdamW([dict(params=decay, weight_decay=0.01), dict(params=[p for p in net.parameters() if p.dim() <= 1], weight_decay=0.0)], lr=3e-4, eps=1e-5, betas=(0.9, 0.98))


def judge(net, guide, files, info):
    total = {}
    for f in files:
        data = load(f, info)
        returns, guesses = [], []
        for at in pieces(data, torch.arange(data.n, device=DEVICE), net.budget // SHARE):
            b = data.take(at)
            with torch.no_grad():
                l = losses(net, b, guide)
                returns.append(b["returns"]), guesses.append(net.value_of(l["guess"]))
            fight = data.fight[at]
            for name, x in (("copy_fight", l["copy"][fight]), ("copy_run", l["copy"][~fight]), ("same_fight", l["same"][fight]), ("same_run", l["same"][~fight]), ("win_loss", l["win"]), ("value_loss", l["value"])):
                s, n = total.get(name, (0.0, 0))
                total[name] = (s + x.sum().item(), n + len(x))
        returns, guesses = torch.cat(returns), torch.cat(guesses)
        s, n = total.get("explained", (0.0, 0))
        total["explained"] = (s + (1 - (returns - guesses).var() / returns.var()).item(), n + 1)
    return {k: round(s / n, 4) for k, (s, n) in total.items()}


def teach(args):
    guide, info = teacher()
    files = sorted(LESSONS.glob("games_*.npz"))
    aside, files = files[-6:], files[:-6]
    net, opt = fresh(args.design, info)
    print(f"{args.design}: {size(net):,} weights, {len(files)} files to learn from, {len(aside)} kept aside", flush=True)
    steps, step, began, rng = args.epochs * len(files) * (32768 // args.minibatch), 0, time.time(), np.random.default_rng(1)
    for epoch in range(args.epochs):
        for f in rng.permutation(len(files)):
            data = load(files[f], info)
            for at in shuffled(data.n).split(args.minibatch):
                if len(at) < args.minibatch:
                    continue
                for group in opt.param_groups:
                    group["lr"] = args.lr * min(1, (step + 1) / 100) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * step / steps)))
                opt.zero_grad(set_to_none=True)
                for part in pieces(data, at, net.budget // SHARE):
                    l = losses(net, data.take(part), guide)
                    # Choices between fights are four times rarer, and at least as important.
                    weight = torch.where(data.fight[part], 1.0, 3.0)
                    ((l["copy"] * weight + 0.25 * l["value"] + 0.25 * l["win"]).sum() / len(at)).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                step += 1
        print(f"  lesson {epoch + 1}/{args.epochs}, {time.time() - began:.0f} s: {judge(net, guide, aside, info)}", flush=True)
    torch.save(dict(net=net.state_dict(), info=info, seconds=time.time() - began), LESSONS / f"taught_{args.design}.pt")


def follow(args):
    """Learns without end from the lessons a running training sets aside (train.py --lessons), always copying its newest save.
    Every 8th file is kept aside to judge on. Stops with a file STOP in its folder, and goes on where it stopped."""
    folder = LAB / "runs" / f"follow-{args.design}{args.tag}"
    folder.mkdir(parents=True, exist_ok=True)
    stop, saved = folder / "STOP", folder / "latest.pt"
    stop.unlink(missing_ok=True)
    guide, info = teacher()
    known = TEACHER.stat().st_mtime
    net, opt = fresh(args.design, info)
    step, decisions, spent = 0, 0, 0.0
    if saved.exists():
        old = torch.load(saved, map_location=DEVICE, weights_only=True)
        net.load_state_dict(old["net"]), opt.load_state_dict(old["opt"])
        step, decisions, spent = old["step"], old["decisions"], old["seconds"]
    for group in opt.param_groups:
        group["lr"] = args.lr
    print(f"{args.design}: {size(net):,} weights, {decisions:,} decisions learned so far; lessons from {LESSONS}, teacher {TEACHER}", flush=True)
    used, began, last_save, last_judge, idle = {}, time.time(), time.time(), 0.0, False
    aside = lambda f: int(f.stem[6:]) % 8 == 0

    def save():
        new = folder / "latest.tmp"
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), info=info, step=step, decisions=decisions, seconds=spent), new)
        new.replace(saved)

    while not stop.exists() and not (0 < args.minutes * 60 <= time.time() - began):
        if TEACHER.stat().st_mtime != known:  # the training saved a newer model: copy that one from now on
            known = TEACHER.stat().st_mtime
            guide, _ = teacher()
        files = sorted(LESSONS.glob("games_*.npz"))
        todo = [f for f in files if not aside(f) and used.get(f.name, 0) < args.passes]
        if not todo:
            if not idle:
                print("waiting for new lessons", flush=True)
            idle = True
            time.sleep(5)
            continue
        idle = False
        f = min(todo, key=lambda f: (used.get(f.name, 0), -int(f.stem[6:])))  # the least used, newest first
        used[f.name] = used.get(f.name, 0) + 1
        for name in list(used):
            if name not in {g.name for g in files}:
                del used[name]
        try:
            data = load(f, info)
        except (OSError, ValueError):  # removed by the training meanwhile
            continue
        t = time.time()
        for at in shuffled(data.n).split(args.minibatch):
            if len(at) < args.minibatch // 2:
                continue
            for group in opt.param_groups:
                group["lr"] = args.lr * min(1, (step + 1) / 100)
            opt.zero_grad(set_to_none=True)
            for part in pieces(data, at, net.budget // SHARE):
                l = losses(net, data.take(part), guide)
                weight = torch.where(data.fight[part], 1.0, 3.0)  # choices between fights are four times rarer, and at least as important
                ((l["copy"] * weight + 0.25 * l["value"] + 0.25 * l["win"]).sum() / len(at)).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            step += 1
            decisions += len(at)
        settle(DEVICE)
        if DEVICE == "mps":
            torch.mps.empty_cache()  # every shape keeps its own memory otherwise
        took = time.time() - t
        spent += took
        if args.load < 1:  # leave the graphics chip to the training part of the time
            time.sleep(took * (1 / args.load - 1))
        if time.time() - last_save > 120:
            save()
            last_save = time.time()
        if time.time() - last_judge > args.judge_minutes * 60:
            kept = [g for g in files if aside(g)][-4:]
            line = dict(step=step, decisions=decisions, minutes=round(spent / 60, 2), speed=round(data.n / took), **(judge(net, guide, kept, info) if kept else {}))
            with open(folder / "log.jsonl", "a") as log:
                log.write(json.dumps(line) + "\n")
            print(f"{decisions:,} decisions, {spent / 60:.1f} min learning, {line['speed']:,} per second: " + ", ".join(f"{k} {v}" for k, v in line.items() if k not in ("step", "decisions", "minutes", "speed")), flush=True)
            last_judge = time.time()
    save()
    print(f"saved after {decisions:,} decisions, {spent / 60:.1f} minutes of learning", flush=True)


def opened(args):
    """--open-cards and the like that are switched on, by their names in habits.OPEN."""
    return {name: w for name in OPEN if (w := getattr(args, f"open_{name}"))}


def learn(net, opt, data, guide, guided, args):
    adv = torch.zeros_like(data.flat["advantages"])
    for group in (data.fight, ~data.fight):
        a = data.flat["advantages"][group]
        adv[group] = (a - a.mean()) / (a.std() + 1e-6)
    spread = None  # --open-cards, --open-shops, --open-events: there no offered option's chance may sink to never (as mac/selfplay.py)
    if opened(args):
        spread = torch.from_numpy(open_weights(data.flat["option_kinds"].cpu().numpy(), data.counts[:, 5].cpu().numpy(), data.fight.cpu().numpy(), data.info, opened(args))).to(adv)
    seen, count = {}, 0
    for _ in range(args.epochs):
        for at in shuffled(data.n).split(args.minibatch):
            if len(at) < args.minibatch // 2:
                continue
            opt.zero_grad(set_to_none=True)
            for part in pieces(data, at, net.budget // SHARE):
                b, fight = data.take(part), data.fight[part]
                l = losses(net, b, guide if guided > 0 else None)
                moved = l["logs"].gather(1, b["actions"].unsqueeze(1)).squeeze(1) - b["log_probs"]
                ratio, a = moved.exp(), adv[part]
                policy = -torch.min(ratio * a, ratio.clamp(0.8, 1.2) * a)
                loss = policy + 0.25 * l["value"] + 0.25 * l["win"] - torch.where(fight, args.entropy_fight, args.entropy_run) * l["entropy"]
                if guided > 0:
                    loss = loss + guided * l["copy"]
                if spread is not None:
                    loss = loss - spread[part] * (l["logs"] * b["option_mask"]).sum(-1) / b["option_mask"].sum(-1).clamp(min=1)
                (loss.sum() / len(at)).backward()
                kl = (ratio - 1 - moved).detach()
                for name, x in (("fight_kl", kl[fight]), ("run_kl", kl[~fight]), ("fight_entropy", l["entropy"][fight]), ("run_entropy", l["entropy"][~fight]), ("value_loss", l["value"])):
                    s, n = seen.get(name, (0.0, 0))
                    seen[name] = (s + x.detach().sum(), n + len(x))
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            count += 1
    returns = data.flat["returns"]
    out = {k: (s / max(1, n)).item() for k, (s, n) in seen.items()}
    out["explained"] = (1 - (returns - data.flat["values"]).var() / (returns.var() + 1e-6)).item()
    return out


def train(args):
    from actor import Actor  # plays the games: Windows only, not needed to teach
    folder = LAB / "runs" / f"design-{args.design}{args.tag}"
    saved = folder / "latest.pt"
    old = torch.load(saved if saved.exists() else args.start or LESSONS / f"taught_{args.design}.pt", map_location=DEVICE, weights_only=True)
    if args.guide > 0 or "info" not in old:
        guide, info = teacher()
        if different := [k for k in VOCABULARY if "info" in old and old["info"][k] != info[k]]:
            raise SystemExit(f"The model's lists differ from the teacher's ({', '.join(different)}): they do not belong together.")
    else:
        guide, info = None, old["info"]  # not guided: the model's own lists are all that is needed
    if saved.exists() and old.get("no_heal", 0.0) != args.no_heal:
        raise SystemExit(f"This training was started with --no-heal {old.get('no_heal', 0.0)} and cannot go on with --no-heal {args.no_heal}: it would no longer be the same experiment.")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "STOP").unlink(missing_ok=True)
    net, opt = fresh(args.design, info)
    began, spent, step, decisions, problems, notes = time.time(), 0.0, 0, 0, {}, []
    if args.no_heal:
        os.environ["SIM_NO_HEAL"] = repr(args.no_heal)  # the game copies read it when they start (Worker.cs)
        print(f"experiment: in practice, healing is not offered at {args.no_heal:.0%} of the rest sites while there is something else to do", flush=True)
    else:
        os.environ.pop("SIM_NO_HEAL", None)
    if opened(args):
        print("every offered option is kept from never being chosen: " + ", ".join(f"--open-{name} {w:g}" for name, w in opened(args).items()), flush=True)
    if saved.exists():  # go on where it stopped
        net.load_state_dict(old["net"]), opt.load_state_dict(old["opt"])
        steady = copy.deepcopy(net)
        steady.load_state_dict(old["steady"])
        step, decisions, spent = old["step"], old["decisions"], old["seconds"]
        print(f"going on after {step} rounds, {decisions:,} decisions, {spent / 60:.0f} minutes", flush=True)
    else:
        net.load_state_dict(old["net"])
        steady = copy.deepcopy(net)  # the average of its recent selves plays the tests
    for group in opt.param_groups:
        group["lr"] = args.lr
    actor = Actor(args.workers, info)
    mlx = DEVICE == "mps" and args.design == "cards"
    if mlx:  # on a Mac the graphics chip answers in MLX (training/mac/brain_mlx.py): more than twice as fast as PyTorch there
        import sys
        sys.path.insert(0, str(Path(__file__).parent / "mac"))
        from brain_mlx import MlxBrain
    playing = lambda model: MlxBrain(model, info) if mlx else model
    actor.net = playing(net)
    workers = Workers(args.workers, f"design-{args.design}{args.tag}-", args.quiet, actor)
    if different := [k for k in VOCABULARY if workers.info[k] != info[k]]:
        workers.stop()
        actor.stop()
        raise SystemExit(f"The game copies' lists differ from those the model was made for ({', '.join(different)}): the game or the game copies' build changed since.")
    if abs(workers.info.get("noHeal", 0.0) - args.no_heal) > 1e-9:
        workers.stop()
        actor.stop()
        raise SystemExit(f"The game copies take healing away at {workers.info.get('noHeal', 0.0):.0%} of the rest sites, not at {args.no_heal:.0%}: they are not built from the current src/SimHost. "
                         "Build it into lab/SimHostGpu-rest and set SIM_BUILD=-rest in this window (see the top of this file).")
    del old
    if args.cores:
        for w in workers.all:
            ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(int(w.process._handle)), ctypes.c_size_t((1 << 2 * args.cores) - 1))
    log = open(folder / "log.jsonl", "a")

    def test(kind):
        actor.net = playing(steady)
        runs, _ = workers.test(0, 10, 900_000_000, args.test_runs)
        actor.net = playing(net)
        line = dict(kind=kind, minutes=round(spent / 60, 1), decisions=decisions, **score(runs))
        print("  test " + show(f"ascension 10, {kind}", line), flush=True)
        with open(folder / "tests.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")

    def save():
        new = folder / "latest.tmp"
        torch.save(dict(net=net.state_dict(), steady=steady.state_dict(), opt=opt.state_dict(), info=info, step=step, decisions=decisions, seconds=spent, no_heal=args.no_heal), new)
        new.replace(saved)

    if step == 0:
        test("taught")
    last_save, last_test = time.time(), time.time()
    share = args.decisions // args.workers
    # Only time spent playing and learning counts, so tests cost neither design anything.
    while (args.minutes == 0 or spent < args.minutes * 60) and not (folder / "STOP").exists():
        t0, asked = time.time(), actor.answered
        parts = workers.each(lambda i, w: w.collect(share, 1 + i * 25_000_000 % 800_000_000 + workers.restarts * 997 + i // 32 * 5_000_000, 10, args.lam))
        t1 = time.time()
        if actor.problem:
            raise actor.problem
        data = Data([q[0] for q in parts], info, DEVICE)
        guided = args.guide * max(0.0, 1 - spent / 60 / max(1e-6, args.guide_minutes))
        stats = learn(net, opt, data, guide, guided, args)
        with torch.no_grad():
            for a, b in zip(steady.parameters(), net.parameters()):
                a.lerp_(b, args.average)
        settle(DEVICE)
        if mlx:
            actor.net = playing(net)  # the games go on with the model just learned
            torch.mps.empty_cache()
        t2 = time.time()
        if not np.isfinite(stats["value_loss"]):
            raise SystemExit("The learning broke down (not a number).")
        runs, notes = np.concatenate([q[1] for q in parts]), [q[2] for q in parts]
        for q in notes:
            for k, v in q["problems"].items():
                problems[k] = problems.get(k, 0) + v
        step, decisions, spent = step + 1, decisions + data.n, spent + t2 - t0
        line = dict(step=step, minutes=round(spent / 60, 2), decisions=decisions, play=round(t1 - t0, 2), learn=round(t2 - t1, 2), guided=round(guided, 3), no_heal=args.no_heal, broken=sum(problems.values()),
                    memory_mb=max(q["memoryMb"] for q in notes), batch=round((actor.answered - asked) / max(1, actor.batches), 1), **stats, **(score(runs) if len(runs) else {}))
        actor.batches = 0
        line |= {f"open_{name}": w for name, w in opened(args).items()}
        log.write(json.dumps(line) + "\n")
        log.flush()
        if time.time() - last_save > 600:
            save()
            last_save = time.time()
        if args.minutes == 0 and time.time() - last_test > args.test_minutes * 60:
            save()
            test(f"after {decisions / 1e6:,.1f} M")
            last_test = time.time()
        if step <= 3 or step % 10 == 0:
            print(f"round {step}: {decisions:,} decisions, {spent / 60:.1f} min, won {line.get('win', 0):.1%}, floor {line.get('floor', 0):.1f}, play {line['play']}s ({line['batch']} games at once), learn {line['learn']}s, "
                  f"explained {stats['explained']:.2f}, kl {stats['fight_kl']:.4f}/{stats['run_kl']:.4f}, entropy {stats['fight_entropy']:.2f}/{stats['run_entropy']:.2f}", flush=True)
    save()
    if args.minutes > 0:
        test("trained")
    print(f"problems: {problems}, game errors {sum(q['gameErrors'] for q in notes)}, replaced workers {workers.restarts}, {(time.time() - began) / 60:.1f} minutes in all", flush=True)
    workers.stop()
    actor.stop()


def check(args):
    guide, info = teacher()
    data = load(sorted(LESSONS.glob("games_*.npz"))[0], info)
    at = shuffled(data.n)[:256]
    b = data.take(at)
    # The same decisions with every draw pile and other pile in another order.
    mixed = dict(b)
    keys = torch.where(b["pile_mask"] > 0, torch.rand_like(b["pile_mask"]), torch.full_like(b["pile_mask"], 2.0)).argsort(1)
    for name in ("pile_kinds", "pile_cards", "pile_marks", "pile_mask"):
        mixed[name] = b[name].gather(1, keys)
    # The same decisions the way a playing game sends them.
    from actor import Actor
    actor = Actor(256, info)
    rows = np.arange(256)
    from actor import FIELDS, ROOM, WHICH
    counts = data.counts[at].cpu().numpy()
    actor.ints[:, :8] = counts
    for name, group, n, whole, place in actor.fields:
        table = data.globals if name == "globals" else data.flat[name]
        for k, i in enumerate(at.tolist()):
            if group is None:
                actor.floats[k, place:place + n] = table[i].cpu().numpy()
                continue
            c, s = counts[k, WHICH.index(group)], int(data.starts[i, WHICH.index(group)])
            x = table[s:s + c].reshape(-1).cpu().numpy()
            (actor.ints if whole else actor.floats)[k, place:place + len(x)] = x
    sent = actor.batch(rows)
    for design in DESIGNS:
        net = DESIGNS[design](info).to(DEVICE).eval()
        path = LESSONS / f"taught_{design}.pt"
        if path.exists():
            net.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True)["net"])
        else:
            for p in net.parameters():  # untrained models score everything the same, which would prove nothing
                p.data.add_(0.02 * torch.randn_like(p))
        with torch.no_grad():
            one, two, three = net(b), net(mixed), net(sent)
            single = [net(data.take(at[k:k + 1])) for k in range(8)]
        m = b["option_mask"] > 0
        spread = one[0][m].std().item()
        print(f"{design:<8} {size(net):,} weights; scores differ by {spread:.3f}; other pile order {(one[0] - two[0])[m].abs().max():.6f}, as sent by a game {(one[0] - three[0][:, :m.shape[1]])[m].abs().max():.6f}, "
              f"alone instead of in a batch {max((s[0][0] - one[0][k, :s[0].shape[1]]).abs().max().item() for k, s in enumerate(single)):.6f}")
    actor.stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["check", "teach", "follow", "train"])
    p.add_argument("design", nargs="?", choices=list(DESIGNS))
    p.add_argument("--minutes", type=float, default=5)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--minibatch", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--cores", type=int, default=0, help="use only this many processor cores for the games")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--decisions", type=int, default=98304)
    p.add_argument("--lam", type=float, default=0.99)
    p.add_argument("--entropy-fight", type=float, default=0.006)
    p.add_argument("--entropy-run", type=float, default=0.03)
    p.add_argument("--open-cards", type=float, default=0, help="at card rewards: this much weight on keeping every offered option's chance away from zero (as mac/selfplay.py); 0: off")
    p.add_argument("--open-shops", type=float, default=0, help="the same in shops; 0: off")
    p.add_argument("--open-events", type=float, default=0, help="the same at events and relic choices; 0: off")
    p.add_argument("--average", type=float, default=0.05)
    p.add_argument("--guide", type=float, default=0.5)
    p.add_argument("--guide-minutes", type=float, default=15)
    p.add_argument("--test-runs", type=int, default=480)
    p.add_argument("--test-minutes", type=float, default=60, help="train --minutes 0: how often to test at A10")
    p.add_argument("--start", type=Path, help="train: the model to start from, for example lab/runs/follow-cards/latest.pt")
    p.add_argument("--tag", default="")
    p.add_argument("--no-heal", type=float, default=0.0, help="train, an experiment: the share of rest sites in practice where healing is not offered while there is something else to do")
    p.add_argument("--lessons", type=Path, default=LESSONS, help="folder with the games_*.npz to learn from, for example lab/runs/regent/lessons")
    p.add_argument("--passes", type=int, default=3, help="follow: how often each lesson file is learned from")
    p.add_argument("--load", type=float, default=1.0, help="follow: largest share of the time the graphics chip may work, for example 0.5")
    p.add_argument("--judge-minutes", type=float, default=10, help="follow: how often to judge on the files kept aside")
    p.add_argument("--teacher", type=Path, help="the model to copy; teacher.pt in the lessons folder unless given, for example lab/runs/regent/latest.pt")
    a = p.parse_args()
    if not 0 <= a.no_heal <= 1:
        p.error("--no-heal takes a share from 0 to 1")
    if not all(0 <= getattr(a, f"open_{name}") <= 1 for name in OPEN):
        p.error("--open-cards, --open-shops and --open-events take a weight from 0 (off) to 1; SpireNet uses 0.003, 0.003 and 0.001")
    LESSONS, TEACHER = a.lessons, a.teacher or a.lessons / "teacher.pt"
    first = a.what in ("teach", "follow")
    a.epochs, a.minibatch, a.lr = a.epochs or (5 if first else 2), a.minibatch or (4096 if first else 8192), a.lr or (3e-4 if a.what == "follow" else 5e-4 if first else 1e-4)
    torch.backends.cuda.matmul.allow_tf32 = True
    if DEVICE == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.38)  # a second training may be using the card
    dict(check=check, teach=teach, follow=follow, train=train)[a.what](a)