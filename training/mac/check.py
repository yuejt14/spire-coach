"""Does the MLX card-by-card give the same answers as nets.CardByCard? Takes a few minutes.
1. One piece, same weights: scores, value, win and every gradient, in 32-bit and in the fast format.
2. The fixed shapes of regroup.by_length(rounded=True) give the same loss and gradients.
3. A few hundred learning steps on fixed decisions: the loss must fall like in PyTorch, with no broken numbers.
  python training/mac/check.py [--steps 300]"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import mlx.core as mx
import numpy as np
import torch
import torch.nn.functional as F

import cards_mlx as cm
import regroup
import speed
from nets import CardByCard

INFO = speed.INFO


def torch_losses(net, b, per_step):
    scores, value, win = net(b)
    logs = torch.log_softmax(scores.float(), -1)
    entropy = -(logs.exp() * logs * b["option_mask"]).sum(-1)
    return (-logs[:, 0] + net.value_loss(value, b["returns"]) + F.binary_cross_entropy_with_logits(win.float(), b["returns"], reduction="none") - 0.01 * entropy).sum() / per_step, (scores, value, win)


def compare(name, ours, theirs, mask=None):
    a = ours.detach().float().cpu().numpy() if isinstance(ours, torch.Tensor) else np.array(ours.astype(mx.float32))
    t = theirs.detach().float().cpu().numpy()
    if mask is not None:
        a, t = a[mask], t[mask]  # mask: a numpy array
    diff = np.abs(a - t).max()
    print(f"  {name:<10} largest difference {diff:.2e}   (largest value {np.abs(t).max():.2e})")
    return diff


def same_answers(device):
    print(f"1. same answers on one piece (the reference is PyTorch 32-bit on {device})")
    torch.manual_seed(1)
    parts = speed.pieces(4096, INFO, "cpu", CardByCard.budget)
    pieces = regroup.by_length(parts, INFO["inFightAt"], "cpu", 6000)
    b = pieces[len(pieces) // 2]
    net = CardByCard(INFO).to(device)
    # Fill the weights that start at zero, so every path really carries numbers.
    with torch.no_grad():
        for blk in net.blocks:
            torch.nn.init.normal_(blk.out.weight, std=0.02)
            torch.nn.init.normal_(blk.down.weight, std=0.02)
    bt = {k: v.to(device) for k, v in b.items()}
    loss, (scores, value, win) = torch_losses(net, bt, len(b["returns"]))
    loss.backward()
    ref = {k: p.grad for k, p in net.named_parameters()}
    with torch.autocast(device, torch.bfloat16):
        net.zero_grad()
        loss16, out16 = torch_losses(net, bt, len(b["returns"]))
    loss16.backward()
    ref16 = {k: p.grad.clone() for k, p in net.named_parameters()}
    w = cm.from_torch(net)
    bm, slots = cm.inputs(b), cm.slots_for(cm.inputs(b), INFO["inFightAt"])
    filled = b["option_mask"].numpy() > 0
    worst = {}
    runs = [("32-bit", False, mx.gpu), ("bf16", True, mx.gpu)]
    if device == "cpu":  # MLX on the processor multiplies in true 32-bit; on the graphics chip its 32-bit multiplications are rounded more
        runs.insert(0, ("32-bit on the processor", False, mx.cpu))
    for label, fast, where in runs:
        mx.set_default_device(where)
        model = cm.Cards(INFO, fast=fast)
        s, v, wn = model(w, bm, slots)
        lm, g = mx.value_and_grad(lambda w: cm.losses(model, w, bm, slots, len(b["returns"])))(w)
        print(f" MLX {label} against PyTorch 32-bit: {len(b['returns'])} decisions, {slots.shape[0]} places")
        worst[label] = max(compare("scores", s, scores, filled), compare("value", v, value), compare("win", wn, win), compare("loss", lm, loss))
        # Left out: weights whose true gradient is zero (score2.bias: adding the same to every score changes nothing), so only rounding is left.
        rels = {k: float(np.abs(np.array(g[k]) - ref[k].cpu().numpy()).max() / ref[k].abs().max().item()) for k in ref if ref[k].abs().max().item() > 1e-6}
        for k in sorted(rels, key=rels.get)[-4:]:
            print(f"    {k}: relative {rels[k]:.1e}, largest gradient {ref[k].abs().max().item():.1e}")
        rel = max(rels.values())
        gd = max(float(np.abs(np.array(g[k]) - ref[k].cpu().numpy()).max()) for k in ref)
        print(f"  {'gradients':<10} largest difference {gd:.2e}; relative to the largest gradient of the same weights, at most {rel:.1e}")
        print(f"  broken numbers: {'none' if all(bool(mx.isfinite(x).all()) for x in g.values()) else 'YES'}")
    mx.set_default_device(mx.gpu)
    print(" PyTorch bf16 (autocast) against PyTorch 32-bit, for comparison:")
    compare("scores", out16[0], scores, filled)
    compare("value", out16[1], value), compare("win", out16[2], win)
    rel16 = max(float((ref16[k] - ref[k]).abs().max() / ref[k].abs().max()) for k in ref if ref[k].abs().max().item() > 1e-6)
    print(f"  {'gradients':<10} relative to the largest gradient of the same weights, at most {rel16:.1e}")
    return worst


def falls(device, steps, lr):
    print(f"3. {steps} learning steps on the same 512 decisions, Adam lr {lr}, both starting from the same weights")
    torch.manual_seed(2)
    parts = speed.pieces(512, INFO, "cpu", CardByCard.budget)
    pieces = regroup.by_length(parts, INFO["inFightAt"], "cpu", 6000)
    net = CardByCard(INFO).to(device)
    w0 = cm.from_torch(net)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    bt = [{k: v.to(device) for k, v in b.items()} for b in pieces]
    learner = cm.Learner(cm.Cards(INFO, fast=True), w0, 512, lr=lr)
    bm = [(cm.inputs(b), cm.slots_for(cm.inputs(b), INFO["inFightAt"])) for b in pieces]
    began, broken = time.perf_counter(), False
    for step in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for b in bt:
            with torch.autocast(device, torch.bfloat16):
                loss, _ = torch_losses(net, b, 512)
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        ml, _, _ = learner.step(bm)
        ml = ml.item()
        broken |= not (np.isfinite(ml) and all(bool(mx.isfinite(x).all()) for x in learner.w.values()))
        if step % (steps // 6) == 0:
            print(f"  step {step:4d}: loss PyTorch bf16 {total:8.4f}   MLX bf16 {ml:8.4f}")
    print(f"  broken numbers in MLX: {'YES' if broken else 'none'} ({time.perf_counter() - began:.0f} s)")


def fixed_shapes():
    """The fixed shapes (wider groups, longer places, filler decisions) must not change the loss or the gradients."""
    print("2. fixed shapes against plain regrouping, 500 decisions, MLX 32-bit on the processor")
    torch.manual_seed(3)
    parts = speed.pieces(500, INFO, "cpu", CardByCard.budget)
    torch.manual_seed(3)
    w = cm.from_torch(CardByCard(INFO))
    mx.set_default_device(mx.cpu)
    model = cm.Cards(INFO, fast=False)
    results = []
    for rounded, step in ((False, 1), (True, regroup.LENGTH_STEP)):
        total, grads = 0.0, None
        pieces = regroup.by_length(parts, INFO["inFightAt"], "cpu", 4000, rounded=rounded)
        for b in pieces:
            bm = cm.inputs(b)
            loss, g = mx.value_and_grad(lambda w: cm.losses(model, w, bm, cm.slots_for(bm, INFO["inFightAt"], step), 500))(w)
            total += loss.item()
            grads = g if grads is None else {k: grads[k] + g[k] for k in g}
        mx.eval(grads)
        results.append((total, grads, len(pieces), sum(len(b["returns"]) for b in pieces)))
    (l0, g0, n0, d0), (l1, g1, n1, d1) = results
    gd = max(float(mx.abs(g0[k] - g1[k]).max().item() / (mx.abs(g0[k]).max().item() + 1e-30)) for k in g0 if mx.abs(g0[k]).max().item() > 1e-6)
    print(f"  plain: {n0} pieces, {d0} decisions; fixed: {n1} pieces, {d1} decisions with the fillers")
    print(f"  loss {l0:.6f} against {l1:.6f}; gradients differ by at most {gd:.1e} of the largest gradient of the same weights")
    mx.set_default_device(mx.gpu)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="mps")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--lr", type=float, default=1e-4)
    a = p.parse_args()
    same_answers("cpu")
    same_answers(a.device)
    fixed_shapes()
    falls(a.device, a.steps, a.lr)


if __name__ == "__main__":
    main()
