"""How fast can this computer learn? Takes about a minute. Needs only PyTorch: no game, no saves, no network.
It uses made-up decisions of about the usual size, and does the same work per decision as the real training.
  python speed.py [--device cuda|mps|cpu] [--seconds 5]
To tune one design for a computer (the plain call above stays the benchmark that compares computers):
  python speed.py --only cards --budget 12000        smaller pieces (the design's own size: see nets.py)
  python speed.py --only cards --numbers fp16        16-bit numbers of the other kind (speed only: real learning would need more care)
  python speed.py --only cards --compile             PyTorch's compiler; on Windows it needs Microsoft's C++ compiler
Does it hold that speed once it is hot? The same steps for an hour without a pause, one line a minute:
  python speed.py --only cards --budget 12000 --minutes 60"""
import argparse
import platform
import subprocess
import time

import torch
import torch.nn.functional as F

from model import RunNet
from nets import DESIGNS, size

# As large as the real tables of the game (v0.111.1), but without its contents.
INFO = dict(cardRows=1261, marks=range(35), powers=range(284), monsters=range(127), relics=range(300), words=range(369), kinds=21, globalSize=52, cardSize=32, enemySize=24, optionSize=32, inFightAt=23)
GROUPS = dict(card=(4.6, 40), enemy=(1.1, 5), relic=(7.0, 24), power=(3.2, 20), pile=(33.8, 110), option=(5.6, 60), word=(1.4, 5), link=(4.3, 45))  # average and most per decision


def pieces(n, info, device, budget):
    """n made-up decisions, cut like in the real training: similar sizes together, so little time goes into padding."""
    counts = {}
    for name, (average, most) in GROUPS.items():
        counts[name] = torch.distributions.Exponential(1 / average).sample((n,)).round().clamp(1 if name == "option" else 0, most).long()
    places = 1 + sum(counts[k] for k in ("card", "enemy", "relic", "pile", "option", "word"))
    order = torch.argsort(places, descending=True)
    out, start = [], 0
    while start < n:
        end = min(n, start + max(1, budget // int(places[order[start]])))
        out.append(decisions({k: v[order[start:end]] for k, v in counts.items()}, info, device))
        start = end
    return out


def decisions(counts, info, device):
    n = len(counts["card"])
    wide = {k: int(v.max().clamp(min=1)) for k, v in counts.items()}
    mask = {k: torch.arange(wide[k]) < counts[k].unsqueeze(1) for k in GROUPS}
    ids = lambda group, most: torch.randint(0, most, (n, wide[group])) * mask[group]
    data = lambda group, width: torch.randn(n, wide[group], width) * mask[group].unsqueeze(-1)
    b = dict(globals=torch.randn(n, info["globalSize"]), card_ids=ids("card", info["cardRows"]), card_marks=ids("card", len(info["marks"])), card_data=data("card", info["cardSize"]),
             enemy_ids=ids("enemy", len(info["monsters"])), enemy_data=data("enemy", info["enemySize"]), relic_ids=ids("relic", len(info["relics"])), relic_amounts=torch.rand(n, wide["relic"]),
             power_owners=ids("power", 1 + wide["enemy"]), power_ids=ids("power", len(info["powers"])), power_amounts=torch.rand(n, wide["power"]),
             pile_kinds=ids("pile", 5), pile_cards=ids("pile", info["cardRows"]), pile_marks=ids("pile", len(info["marks"])),
             option_kinds=ids("option", info["kinds"]), option_words=ids("option", len(info["words"])), option_relics=ids("option", len(info["relics"])),
             option_enemies=ids("option", wide["enemy"]), option_data=data("option", info["optionSize"]), words=ids("word", len(info["words"])),
             link_options=ids("link", wide["option"]), link_cards=ids("link", wide["card"]), returns=torch.rand(n))
    b |= {f"{k}_mask": m.float() for k, m in mask.items()}
    b["globals"][:, info["inFightAt"]] = (torch.rand(n) < 0.8).float()
    return {k: v.to(device) for k, v in b.items()}


def wait(device):
    if device != "cpu":
        getattr(torch, device).synchronize()


def step(net, run, opt, parts, per_step, device, numbers):
    """One learning step like the real ones: forwards, backwards and an update of the weights. Returns the seconds it took."""
    t = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    for b in parts:
        with torch.autocast(device, torch.float16 if numbers == "fp16" else torch.bfloat16, enabled=numbers != "32"):
            scores, value, win = run(b)
        logs = torch.log_softmax(scores.float(), -1)
        entropy = -(logs.exp() * logs * b["option_mask"]).sum(-1)
        judged = net.value_loss(value, b["returns"]) if hasattr(net, "value_loss") else (value.float() - b["returns"]).square()
        ((-logs[:, 0] + judged + F.binary_cross_entropy_with_logits(win.float(), b["returns"], reduction="none") - 0.01 * entropy).sum() / per_step).backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    wait(device)
    return time.perf_counter() - t


def measure(name, net, parts, per_step, device, seconds, numbers="bf16", run=None):
    """Learning steps for some seconds. Prints decisions per second of the best third.
    run: the model to call, when it is a compiled copy of net."""
    opt = torch.optim.Adam(net.parameters(), lr=1e-5)
    run = run or net
    speeds, began = [], time.perf_counter()
    while time.perf_counter() - began < seconds or len(speeds) < 4:
        speeds.append(per_step / step(net, run, opt, parts, per_step, device, numbers))
    best = sorted(speeds[1:], reverse=True)  # the first step only warms up; other programs can only slow a step down
    best = best[:max(1, len(best) // 3)]
    print(f"{name:<34} {size(net) / 1e6:4.1f} million weights: {sum(best) / len(best):9,.0f} decisions per second ({len(speeds)} steps)", flush=True)


def ask_card():
    """Starts asking the graphics card for its temperature, power, load and memory (nvidia-smi), without waiting for the
    answer: it is asked while the steps still run, since a card that has just stopped working reports little load and power."""
    try:
        return subprocess.Popen(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    except OSError:
        return None  # no such program: not an NVIDIA card


def card(asked):
    """What ask_card's question brought, as the end of a line; nothing if there was no answer."""
    if asked is None:
        return ""
    try:
        told = asked.communicate(timeout=10)[0].strip().splitlines()[0].split(",")
    except (OSError, subprocess.SubprocessError, IndexError):
        asked.kill()
        return ""
    if len(told) != 4:
        return ""
    return "; card " + ", ".join(f"{x.strip()} {unit}" for x, unit in zip(told, ("C", "W", "% busy", "MB")))  # a laptop may say [N/A] for one of them


def steady(name, net, parts, per_step, device, minutes, numbers="bf16", run=None):
    """The same learning steps for minutes on end, one line a minute: the speed over all steps of that minute (not the best
    third as measure takes: here the slow steps are the point), its slowest step, and what the graphics card says.
    Shows whether a computer holds its speed once it is hot."""
    opt = torch.optim.Adam(net.parameters(), lr=1e-5)
    run = run or net
    step(net, run, opt, parts, per_step, device, numbers)  # the first step only warms up
    print(f"{name}, {size(net) / 1e6:.1f} million weights, {minutes:g} minutes without a pause", flush=True)
    began, lines = time.perf_counter(), []  # a line: the steps of one minute and the seconds they took
    while time.perf_counter() - began < minutes * 60:
        # Minutes end by the clock (began + 60, + 120, ...), so a step that runs over shortens the next line, not the run's last.
        took, since, asked = [], time.perf_counter(), None
        until = min(began + 60 * (len(lines) + 1), began + minutes * 60)
        while time.perf_counter() < until or not took:
            if asked is None and device == "cuda" and time.perf_counter() > until - 10:
                asked = ask_card()
            took.append(step(net, run, opt, parts, per_step, device, numbers))
        lines.append((len(took), time.perf_counter() - since))
        print(f"minute {len(lines):3}: {len(took) * per_step / lines[-1][1]:9,.0f} decisions per second (slowest step {per_step / max(took):,.0f}; {len(took)} steps"
              f"{f' in {lines[-1][1]:.0f} seconds' if lines[-1][1] < 50 else ''}){card(asked)}", flush=True)
    whole = [n * per_step / seconds for n, seconds in lines if seconds >= 30] or [n * per_step / seconds for n, seconds in lines]  # a short last line is no minute
    end = lines[-10:]
    late = sum(n for n, _ in end) * per_step / sum(seconds for _, seconds in end)
    print(f"first minute {whole[0]:,.0f}, fastest {max(whole):,.0f}, slowest {min(whole):,.0f}; the last {len(end)} minutes {late:,.0f} decisions per second: "
          f"{late / max(whole):.0%} of the fastest minute", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--seconds", type=float, default=5)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--only", choices=["small", "summary", "cards"], help="measure this design alone")
    p.add_argument("--budget", type=int, help="places a piece, in place of the design's own")
    p.add_argument("--numbers", choices=["bf16", "fp16", "32"], default="bf16")
    p.add_argument("--compile", action="store_true", help="with torch.compile")
    p.add_argument("--minutes", type=float, help="with --only: run this long without a pause and print the speed of every minute (does the computer hold it once it is hot?); --seconds then counts for nothing")
    a = p.parse_args()
    if a.minutes is not None and (a.minutes <= 0 or not a.only):
        p.error("--minutes takes a time above 0 and needs --only: one design, run for that long")
    print(f"{platform.system()} {platform.machine()}, PyTorch {torch.__version__}, on {a.device}", flush=True)
    if a.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(1)
    batch = a.batch
    for key, name, make in (("small", "small (today's training)", RunNet), ("summary", "summary design", DESIGNS["summary"]), ("cards", "card-by-card design", DESIGNS["cards"])):
        if a.only not in (None, key):
            continue
        net = make(INFO).to(a.device)
        parts = pieces(batch, INFO, a.device, a.budget or getattr(make, "budget", 1 << 30))
        changed = [f"{len(parts)} pieces of {a.budget} places"] * bool(a.budget) + [f"numbers {a.numbers}"] * (a.numbers != "bf16") + ["compiled"] * a.compile
        name, run = name + (" (" + ", ".join(changed) + ")" if changed else ""), torch.compile(net, dynamic=True) if a.compile else None
        if a.minutes:
            steady(name, net, parts, batch, a.device, a.minutes, a.numbers, run)
        else:
            measure(name, net, parts, batch, a.device, a.seconds, a.numbers, run)


if __name__ == "__main__":
    main()
