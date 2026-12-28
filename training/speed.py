"""How fast can this computer learn? Takes about a minute. Needs only PyTorch: no game, no saves, no network.
It uses made-up decisions of about the usual size, and does the same work per decision as the real training.
  python speed.py [--device cuda|mps|cpu] [--seconds 5]"""
import argparse
import platform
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


def measure(name, net, parts, per_step, device, seconds):
    """Learning steps like the real ones: forwards, backwards and an update of the weights. Returns decisions per second of the best third."""
    opt = torch.optim.Adam(net.parameters(), lr=1e-5)
    speeds, began = [], time.perf_counter()
    while time.perf_counter() - began < seconds or len(speeds) < 4:
        t = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        for b in parts:
            with torch.autocast(device, torch.bfloat16):
                scores, value, win = net(b)
            logs = torch.log_softmax(scores.float(), -1)
            entropy = -(logs.exp() * logs * b["option_mask"]).sum(-1)
            judged = net.value_loss(value, b["returns"]) if hasattr(net, "value_loss") else (value.float() - b["returns"]).square()
            ((-logs[:, 0] + judged + F.binary_cross_entropy_with_logits(win.float(), b["returns"], reduction="none") - 0.01 * entropy).sum() / per_step).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        wait(device)
        speeds.append(per_step / (time.perf_counter() - t))
    best = sorted(speeds[1:], reverse=True)  # the first step only warms up; other programs can only slow a step down
    best = best[:max(1, len(best) // 3)]
    print(f"{name:<34} {size(net) / 1e6:4.1f} million weights: {sum(best) / len(best):9,.0f} decisions per second ({len(speeds)} steps)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--seconds", type=float, default=5)
    p.add_argument("--batch", type=int, default=4096)
    a = p.parse_args()
    print(f"{platform.system()} {platform.machine()}, PyTorch {torch.__version__}, on {a.device}", flush=True)
    if a.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(1)
    batch = a.batch
    for name, make in (("small (today's training)", RunNet), ("summary design", DESIGNS["summary"]), ("card-by-card design", DESIGNS["cards"])):
        measure(name, make(INFO).to(a.device), pieces(batch, INFO, a.device, getattr(make, "budget", 1 << 30)), batch, a.device, a.seconds)


if __name__ == "__main__":
    main()
