"""designs.py follow for the card-by-card design, with the learning done in Apple's MLX: about twice as fast on a Mac.
The same lessons, teacher, losses and optimiser (AdamW), and the same folder and save file, so either program goes on where the other stopped.
  python training/mac/follow.py --lessons lab/runs/RUN/lessons --teacher lab/runs/RUN/latest.pt [--load 0.5]
  python training/mac/follow.py --lessons lab/runs/RUN/lessons --teacher lab/runs/RUN/latest.pt --check     one learning step next to PyTorch's
Stops with a file STOP in its folder (lab/runs/follow-cards)."""
import argparse
from copy import deepcopy
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import mlx.core as mx
import numpy as np
import torch
import torch.nn.functional as F

import cards_mlx as cm
import designs
from model import RunNet
from nets import size
from regroup import COUNT_STEP, LENGTH_STEP, STEPS, up
from train import SPARSE, Data
from worker import LAB

GROUPS = ("card", "enemy", "relic", "power", "pile", "option", "word", "link")  # the order of the counts
FIELDS = SPARSE | {"wanted": (5, 1)}  # what the teacher would do, one number per option
F32 = mx.float32


def teacher(path):
    """The model to copy, on the processor: it is small, and so leaves the graphics chip to the learning."""
    old = torch.load(path, map_location="cpu", weights_only=True)
    net = RunNet(old["info"]).eval()
    net.load_state_dict(old["net"])
    return net, old["info"]


def read(path, info):
    with np.load(path) as f:
        part = {k: f[k] for k in f.files}
    part = {k: v.astype(np.float32) if v.dtype == np.float16 else v.astype(np.int32) if v.dtype == np.int16 else v for k, v in part.items()}
    return Data([part], info, "cpu")


def wanted(guide, data):
    """The teacher's choice for every option of every decision, as log-probabilities, flat like the options themselves."""
    out = torch.zeros(len(data.flat["option_kinds"]))
    with torch.no_grad():
        for at in torch.argsort(data.size).split(2048):  # similar sizes together, so little is padded
            b = data.take(at)
            logs = torch.log_softmax(guide(b)[0].float(), -1)
            mask = b["option_mask"] > 0
            spots = data.starts[at, 5:6] + torch.arange(mask.shape[1])
            out[spots[mask]] = logs[mask]
    return out.numpy()


class Lessons:
    """The decisions of one file, kept flat on the processor and handed out in pieces of fixed shapes (see regroup.py),
    so that MLX reuses its compiled code from piece to piece."""

    def __init__(self, data, info, guide, budget):
        self.n, self.budget = data.n, budget
        self.counts, self.starts = data.counts.numpy(), data.starts.numpy()
        self.each = dict(globals=data.globals.numpy(), returns=data.flat["returns"].numpy(), win_returns=data.flat["win_returns"].numpy().clip(0, 1),
                         weight=np.where(data.fight.numpy(), 1.0, 3.0).astype(np.float32))  # choices between fights are four times rarer, and at least as important
        self.flat = {k: data.flat[k].numpy() for k in SPARSE}
        # guide None: nothing is copied from a teacher (self-play once its guiding has ended), so there is no need to ask it
        self.flat = {k: v.astype(np.int32) if v.dtype == np.int64 else v for k, v in self.flat.items()}
        self.flat["wanted"] = wanted(guide, data) if guide is not None else np.zeros(len(self.flat["option_kinds"]), np.float32)
        # Places a decision really fills: during a fight the whole deck is left out (nets.CardByCard).
        deck = np.concatenate([[0], np.cumsum(self.flat["pile_kinds"] == 4)])
        first, count = self.starts[:, 4], self.counts[:, 4]
        piles = count - np.where(data.fight.numpy(), deck[first + count] - deck[first], 0)
        self.length = 1 + self.counts[:, [5, 0, 1, 2, 6]].sum(1) + piles

    def take(self, rows):
        """One piece as MLX arrays, and its length. Widths are rounded up, and filler decisions (keep = 0) fill it to a round number."""
        n, count = len(rows), up(len(rows), COUNT_STEP)

        def fill(x):
            if n == count:
                return x
            out = np.zeros((count, *x.shape[1:]), x.dtype)
            out[:n] = x
            return out

        counts, starts = self.counts[rows], self.starts[rows]
        b = {k: fill(v[rows]) for k, v in self.each.items()}
        b["keep"] = fill(np.ones(n, np.float32))
        spots, masks, wide = [], [], {}
        for k, group in enumerate(GROUPS):
            wide[group] = up(max(1, int(counts[:, k].max())), STEPS[group])
            steps = np.arange(wide[group])
            mask = steps < counts[:, k:k + 1]
            spots.append((starts[:, k:k + 1] + steps) * mask)
            masks.append(mask)
            b[f"{group}_mask"] = fill(mask.astype(np.float32))
        for name, (k, _) in FIELDS.items():
            table = self.flat[name]
            if len(table) == 0:
                table = np.zeros((1, *table.shape[1:]), table.dtype)
            b[name] = fill(table[spots[k]] * (masks[k] if table.ndim == 1 else masks[k][..., None]))
        if n < count:
            b["option_mask"][n:, 0] = 1  # a filler still has one option, so its numbers stay finite
        places = 1 + sum(wide[g] for g in ("option", "card", "enemy", "relic", "word", "pile"))
        slots = mx.zeros((min(places, up(max(1, int(self.length[rows].max())), LENGTH_STEP)),), dtype=mx.int8)
        return {k: mx.array(v) for k, v in b.items()}, slots

    def pieces(self, at):
        """The decisions at, longest first, in pieces of at most budget places (decisions x longest)."""
        order = at[np.argsort(-self.length[at], kind="stable")]
        start = 0
        while start < len(order):
            count = max(COUNT_STEP, self.budget // up(int(self.length[order[start]]), LENGTH_STEP) // COUNT_STEP * COUNT_STEP)
            yield self.take(order[start:start + count])
            start += count


def losses(model, w, b, slots):
    """As designs.follow: copy the teacher, and learn what the run will bring and whether it will be won. Summed over the piece."""
    scores, value, win = model(w, b, slots)
    logs = cm.log_softmax(scores)
    copy = (mx.exp(b["wanted"]) * (b["wanted"] - logs) * b["option_mask"]).sum(-1)
    each = copy * b["weight"] + 0.25 * model.value_loss(value, b["returns"]) + 0.25 * cm.bce_with_logits(win, b["win_returns"])
    return (each * b["keep"]).sum()


class Follower:
    """The learning step of designs.follow: the gradients of all pieces added up, clipped to 1, and a step of AdamW (as torch.optim.AdamW)."""

    def __init__(self, model, weights, m, v, t, betas=(0.9, 0.98), eps=1e-5, decay=0.01, clip=1.0, eval_every=8, rule=None):
        """rule: what to learn from, as losses above (which it is unless another is given): the loss summed over a piece. It may
        return a row of numbers with it, which are added up over the step and left in self.notes."""
        self.w, self.m, self.v, self.t, self.betas, self.eval_every = weights, m, v, t, betas, eval_every
        self.notes = None
        # The weights of the multiplications are turned into the fast format once a step, not once a piece (see cards_mlx.Learner).
        self.cast = [k for k in weights if model.kind != F32 and model.multiplied(k)]
        rule = rule or losses  # fixed here: the step is only built when it first runs

        def both(w, b, slots):
            out = rule(model, w, b, slots)
            return out if isinstance(out, tuple) else (out, mx.zeros((1,)))

        slope = mx.value_and_grad(both)

        def first(w, b, slots):
            (loss, notes), g = slope(w, b, slots)
            return loss, notes, {k: x.astype(F32) for k, x in g.items()}

        def more(w, b, slots, total, noted, grads):
            (loss, notes), g = slope(w, b, slots)
            return total + loss, noted + notes, {k: grads[k] + g[k].astype(F32) for k in g}

        def cast(w):
            return {k: (x.astype(model.kind) if k in self.cast else x) for k, x in w.items()}

        def update(w, grads, m, v, lr, share, bc1, bc2):
            grads = {k: g * share for k, g in grads.items()}
            norm = mx.sqrt(sum((g ** 2).sum() for g in grads.values()))
            scale = mx.minimum(clip / (norm + 1e-6), 1.0)
            b1, b2 = betas
            new_w, new_m, new_v = {}, {}, {}
            for k in w:
                g = grads[k] * scale
                new_m[k] = b1 * m[k] + (1 - b1) * g
                new_v[k] = b2 * v[k] + (1 - b2) * g * g
                kept = w[k] * (1 - lr * decay) if w[k].ndim > 1 else w[k]  # tables and layers shrink a little; biases and norms do not
                new_w[k] = kept - (lr / bc1) * new_m[k] / (mx.sqrt(new_v[k]) / mx.sqrt(bc2) + eps)
            return new_w, new_m, new_v, norm

        self.first, self.more, self.update, self.cast_w = mx.compile(first), mx.compile(more), mx.compile(update), mx.compile(cast)

    def step(self, pieces, decisions, lr):
        """pieces: (inputs, slots) one after the other. Returns the loss per decision and the gradient norm before clipping."""
        w = self.cast_w(self.w) if self.cast else self.w
        total = noted = grads = None
        for i, (b, slots) in enumerate(pieces):
            total, noted, grads = self.first(w, b, slots) if grads is None else self.more(w, b, slots, total, noted, grads)
            if i % self.eval_every == self.eval_every - 1:
                mx.eval(total, noted, grads)  # a few pieces at a time, so memory stays small
        self.t += 1
        b1, b2 = self.betas
        self.w, self.m, self.v, norm = self.update(self.w, grads, self.m, self.v, mx.array(lr, F32), mx.array(1 / decisions, F32), mx.array(1 - b1 ** self.t, F32), mx.array(1 - b2 ** self.t, F32))
        mx.eval(self.w, self.m, self.v, total, noted, norm)
        self.notes = np.array(noted)
        return total.item() / decisions, norm.item()


def from_save(net, opt):
    """Weights and optimiser memory of a PyTorch save, as MLX arrays by name."""
    w, m, v, t = cm.from_torch(net), {}, {}, 0
    for name, p in net.named_parameters():
        state = opt.state.get(p)
        m[name] = mx.array(state["exp_avg"].float().cpu().numpy()) if state else mx.zeros_like(w[name])
        v[name] = mx.array(state["exp_avg_sq"].float().cpu().numpy()) if state else mx.zeros_like(w[name])
        t = max(t, int(state["step"]) if state else 0)
    return w, m, v, t


def to_save(learner, net, opt):
    """The other way round, so that the save file is PyTorch's own and designs.py reads it."""
    cm.to_torch(learner.w, net)
    for name, p in net.named_parameters():
        opt.state[p] = dict(step=torch.tensor(float(learner.t)), exp_avg=torch.from_numpy(np.array(learner.m[name])), exp_avg_sq=torch.from_numpy(np.array(learner.v[name])))


def shell(info):
    """A PyTorch model and optimiser on the processor, only to read and write saves and to judge."""
    net, opt = designs.fresh("cards", info)
    return net.cpu(), opt


def follow(args):
    folder = LAB / "runs" / f"follow-cards{args.tag}"
    folder.mkdir(parents=True, exist_ok=True)
    stop, saved = folder / "STOP", folder / "latest.pt"
    stop.unlink(missing_ok=True)
    guide, info = teacher(args.teacher)
    known = args.teacher.stat().st_mtime
    net, opt = shell(info)
    step, decisions, spent = 0, 0, 0.0
    if saved.exists():
        old = torch.load(saved, map_location="cpu", weights_only=True)
        net.load_state_dict(old["net"]), opt.load_state_dict(old["opt"])
        step, decisions, spent = old["step"], old["decisions"], old["seconds"]
    learner = Follower(cm.Cards(info), *from_save(net, opt))
    print(f"cards in MLX {mx.__version__}: {size(net):,} weights, {decisions:,} decisions learned so far; lessons from {args.lessons}, teacher {args.teacher}", flush=True)
    used, began, last_save, last_judge, idle, rng = {}, time.time(), time.time(), 0.0, False, np.random.default_rng()
    aside = lambda f: int(f.stem[6:]) % 8 == 0

    def save():
        to_save(learner, net, opt)
        new = folder / "latest.tmp"
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), info=info, step=step, decisions=decisions, seconds=spent), new)
        new.replace(saved)

    def judge(files):
        """With designs.py's own judge, so the numbers go on in the same log."""
        cm.to_torch(learner.w, net)
        net.to(designs.DEVICE)
        try:
            return designs.judge(net, designs.teacher()[0], files, info)
        finally:
            net.cpu()
            if designs.DEVICE == "mps":
                torch.mps.empty_cache()

    while not stop.exists() and not (0 < args.minutes * 60 <= time.time() - began):
        if args.teacher.stat().st_mtime != known:  # the training saved a newer model: copy that one from now on
            known = args.teacher.stat().st_mtime
            guide, _ = teacher(args.teacher)
        files = sorted(args.lessons.glob("games_*.npz"))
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
        t = time.time()
        try:
            lessons = Lessons(read(f, info), info, guide, args.budget)
        except (OSError, ValueError):  # removed by the training meanwhile
            continue
        loss = 0.0
        for at in np.array_split(rng.permutation(lessons.n), max(1, round(lessons.n / args.minibatch))):
            loss, _ = learner.step(lessons.pieces(at), len(at), args.lr * min(1, (step + 1) / 100))
            step += 1
            decisions += len(at)
        if not np.isfinite(loss):
            raise SystemExit("The learning broke down (not a number). Stopped without saving; the last good save is untouched.")
        took = time.time() - t
        spent += took
        if args.load < 1:  # leave the graphics chip to the training part of the time
            time.sleep(took * (1 / args.load - 1))
        if time.time() - last_save > 120:
            save()
            last_save = time.time()
        if time.time() - last_judge > args.judge_minutes * 60:
            kept = [g for g in files if aside(g)][-4:]
            line = dict(step=step, decisions=decisions, minutes=round(spent / 60, 2), speed=round(lessons.n / took), **(judge(kept) if kept else {}))
            with open(folder / "log.jsonl", "a") as log:
                log.write(json.dumps(line) + "\n")
            print(f"{decisions:,} decisions, {spent / 60:.1f} min learning, {line['speed']:,} per second, memory {mx.get_active_memory() / 2 ** 30:.1f} GB: "
                  + ", ".join(f"{k} {v}" for k, v in line.items() if k not in ("step", "decisions", "minutes", "speed")), flush=True)
            last_judge = time.time()
    save()
    print(f"saved after {decisions:,} decisions, {spent / 60:.1f} minutes of learning", flush=True)


def check(args):
    """One learning step on the same decisions, from the same save, in PyTorch and in MLX. Nothing is saved.
    The yardstick is PyTorch 32-bit on the processor; PyTorch bf16 on the graphics chip is what designs.py follow uses."""
    guide, info = teacher(args.teacher)
    saved = LAB / "runs" / f"follow-cards{args.tag}" / "latest.pt"
    old = torch.load(saved, map_location="cpu", weights_only=True) if saved.exists() else None
    data = read(sorted(args.lessons.glob("games_*.npz"))[-2], info)
    at = np.random.default_rng(1).permutation(data.n)[:512]
    lr = args.lr

    def start(device="cpu"):
        net, opt = shell(info)
        net.to(device)  # before the optimiser is loaded, so that its memory lands next to the weights
        if old:  # a copy each time: PyTorch may keep the saved tensors themselves, and its step would change them for the next start
            mine = deepcopy(old)
            net.load_state_dict(mine["net"]), opt.load_state_dict(mine["opt"])
        for group in opt.param_groups:
            group["lr"] = lr
        return net, opt

    def torch_step(device, fast):
        net, opt = start(device)
        before = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        total, d = 0.0, Data([{k: v for k, v in data_np.items()}], info, device)
        for part in torch.from_numpy(at[np.argsort(-data.size.numpy()[at], kind="stable")]).split(64):
            part = part.to(device)
            b, bc = d.take(part), data.take(part.cpu())
            with torch.autocast(device, torch.bfloat16, enabled=fast):
                scores, value, win = net(b)
            logs = torch.log_softmax(scores.float(), -1)
            with torch.no_grad():
                aim = torch.log_softmax(guide(bc)[0].float(), -1).to(device)
            kl = (aim.exp() * (aim - logs) * b["option_mask"]).sum(-1)
            loss = (kl * torch.where(d.fight[part], 1.0, 3.0) + 0.25 * net.value_loss(value, b["returns"]) + 0.25 * F.binary_cross_entropy_with_logits(win, b["win_returns"].clamp(0, 1), reduction="none")).sum() / len(at)
            loss.backward()
            total += loss.item()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0).item()
        opt.step()
        return total, norm, before, {k: v.detach().cpu() - before[k] for k, v in net.state_dict().items()}

    with np.load(sorted(args.lessons.glob("games_*.npz"))[-2]) as f:
        data_np = {k: f[k].astype(np.float32) if f[k].dtype == np.float16 else f[k].astype(np.int32) if f[k].dtype == np.int16 else f[k] for k in f.files}
    total, norm, before, ref = torch_step("cpu", False)
    size_ref = np.sqrt(sum(float((v.double() ** 2).sum()) for v in ref.values()))

    def gap(moved):
        """How far a step lies from the yardstick's, as a share of the yardstick's size, over all weights together."""
        return np.sqrt(sum(float(((moved[k].double() - ref[k].double()) ** 2).sum()) for k in ref)) / size_ref

    print(f"one step on {len(at)} decisions from {'the save in ' + str(saved.parent) if old else 'fresh weights'}, lr {lr}")
    print(f"  PyTorch 32-bit on the processor (yardstick): loss {total:.6f}, gradient norm {norm:.5f}")
    if designs.DEVICE == "mps":
        t16, n16, _, m16 = torch_step("mps", True)
        print(f"  PyTorch bf16 on the graphics chip (designs.py follow): loss {t16:.6f}, gradient norm {n16:.5f}; step off by {gap(m16):.1%}")
        torch.mps.empty_cache()
    for label, fast, where in (("MLX 32-bit on the processor", False, mx.cpu), ("MLX 32-bit on the graphics chip", False, mx.gpu), ("MLX bf16 on the graphics chip (as used)", True, mx.gpu)):
        mx.set_default_device(where)
        net2, opt2 = start()
        learner = Follower(cm.Cards(info, fast=fast), *from_save(net2, opt2))
        ours, n2 = learner.step(Lessons(data, info, guide, args.budget).pieces(at), len(at), lr)
        to_save(learner, net2, opt2)
        shell(info)[1].load_state_dict(opt2.state_dict())  # the save is one PyTorch reads
        moved = {k: v.detach().cpu() - before[k] for k, v in net2.state_dict().items()}
        print(f"  {label}: loss {ours:.6f}, gradient norm {n2:.5f}; step off by {gap(moved):.1%}")
    mx.set_default_device(mx.gpu)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--lessons", type=Path, required=True, help="folder with the games_*.npz to learn from, for example lab/runs/regent/lessons")
    p.add_argument("--teacher", type=Path, required=True, help="the model to copy, for example lab/runs/regent/latest.pt")
    p.add_argument("--minutes", type=float, default=0, help="0 = until told to stop")
    p.add_argument("--minibatch", type=int, default=4096)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--budget", type=int, default=4000, help="places a piece (decisions x longest)")
    p.add_argument("--passes", type=int, default=3, help="how often each lesson file is learned from")
    p.add_argument("--load", type=float, default=1.0, help="largest share of the time the graphics chip may work, for example 0.5")
    p.add_argument("--judge-minutes", type=float, default=10, help="how often to judge on the files kept aside")
    p.add_argument("--tag", default="")
    p.add_argument("--check", action="store_true", help="compare one learning step with PyTorch's, then end")
    a = p.parse_args()
    designs.LESSONS, designs.TEACHER = a.lessons, a.teacher
    (check if a.check else follow)(a)
