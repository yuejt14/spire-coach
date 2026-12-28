"""Does our code leave speed unused on this computer? Takes one to two minutes, and needs no game and no network.
1. Raw maths: how fast can the chip multiply at all, in PyTorch and (if installed) in Apple's MLX?
2. The heart of the card-by-card design, the same learning work in both.
3. The whole card-by-card design in PyTorch with one thing changed at a time.
  python mac_speed.py [--device mps|cuda|cpu] [--small]"""
import argparse
import platform
import time

import torch
import torch.nn.functional as F

import speed
from nets import Block, CardByCard

GAMES, PLACES, WIDE, LAYERS, HEADS = 738, 65, 256, 6, 8  # one piece of a real learning step
KINDS = {"32-bit": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


def best(step, seconds, least=4):
    """Seconds of the quicker half of the steps; the first two only warm up."""
    times, began = [], time.perf_counter()
    while time.perf_counter() - began < seconds or len(times) < least:
        t = time.perf_counter()
        step()
        times.append(time.perf_counter() - t)
    times = sorted(times[2:])
    return sum(times[:max(1, len(times) // 2)]) / max(1, len(times) // 2)


def tell(name, text):
    print(f"  {name:<44} {text}", flush=True)


def attempt(name, call):
    try:
        tell(name, call())
    except Exception as e:  # noqa: BLE001 - one missing feature must not end the test
        tell(name, f"did not work: {type(e).__name__}: {str(e).splitlines()[0][:110]}")


def torch_part(device, small):
    n, m = (256, 64) if small else (4096, GAMES)
    seconds = 0.2 if small else 0.8

    def multiply(kind, a_shape, b_shape):
        a, b = torch.randn(a_shape, device=device, dtype=kind), torch.randn(b_shape, device=device, dtype=kind)

        def step():
            for _ in range(4):
                a @ b
            speed.wait(device)
        work = 8 * a.numel() * b_shape[-1]  # a multiplication and an addition each, four times
        return f"{work / best(step, seconds) / 1e12:6.2f} trillion operations per second"

    print("1. raw maths, PyTorch")
    for label, kind in KINDS.items():
        attempt(f"{label}, large tables", lambda: multiply(kind, (n, n), (n, n)))
        attempt(f"{label}, tables like ours", lambda: multiply(kind, (m, PLACES, WIDE), (WIDE, 4 * WIDE)))

    def heart(kind, compiled=False):
        torch.manual_seed(1)
        blocks = torch.nn.ModuleList(Block(WIDE, HEADS) for _ in range(LAYERS)).to(device)
        x = torch.randn(m, PLACES, WIDE, device=device)
        mask = (torch.arange(PLACES, device=device) < torch.randint(PLACES // 2, PLACES + 1, (m, 1), device=device))[:, None, None, :]

        def forward(x):
            for block in blocks:
                x = block(x, mask)
            return x
        run = torch.compile(forward) if compiled else forward

        def step():
            blocks.zero_grad(set_to_none=True)
            with torch.autocast(device, kind, enabled=kind != torch.float32):
                y = run(x)
            y.float().square().mean().backward()
            speed.wait(device)
        took = best(step, 2 * seconds)
        return f"{m / took:9,.0f} decisions per second" + ("" if all(torch.isfinite(p.grad).all() for p in blocks.parameters()) else "  (gave broken numbers!)")

    print("2. heart of card-by-card, PyTorch")
    for label, kind in KINDS.items():
        attempt(label, lambda: heart(kind))
    attempt("bf16, compiled", lambda: heart(torch.bfloat16, True))


def mlx_part(small):
    try:
        import mlx.core as mx
        import mlx.nn as nn
        from mlx.utils import tree_flatten, tree_map
    except ImportError:
        print("MLX is not installed; its half of the test is skipped")
        return
    n, m = (256, 64) if small else (4096, GAMES)
    seconds = 0.2 if small else 0.8
    kinds = {"32-bit": mx.float32, "bf16": mx.bfloat16, "fp16": mx.float16}
    version = getattr(mx, "__version__", "?")

    def multiply(kind, a_shape, b_shape):
        a, b = mx.random.normal(a_shape).astype(kind), mx.random.normal(b_shape).astype(kind)
        mx.eval(a, b)
        # A little different each time, so that MLX cannot reuse an answer.
        step = lambda: mx.eval([a @ (b * k) for k in (1, 2, 3, 4)])
        return f"{8 * a.size * b_shape[-1] / best(step, seconds) / 1e12:6.2f} trillion operations per second"

    print(f"1. raw maths, MLX {version}")
    for label, kind in kinds.items():
        attempt(f"{label}, large tables", lambda: multiply(kind, (n, n), (n, n)))
        attempt(f"{label}, tables like ours", lambda: multiply(kind, (m, PLACES, WIDE), (WIDE, 4 * WIDE)))

    class MlxBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.n1, self.n2 = nn.LayerNorm(WIDE), nn.LayerNorm(WIDE)
            self.qkv, self.out = nn.Linear(WIDE, 3 * WIDE, bias=False), nn.Linear(WIDE, WIDE, bias=False)
            self.up, self.down = nn.Linear(WIDE, 4 * WIDE), nn.Linear(4 * WIDE, WIDE)

        def __call__(self, x, mask):
            a, w, d = x.shape
            parts = self.qkv(self.n1(x)).reshape(a, w, 3, HEADS, d // HEADS).transpose(2, 0, 3, 1, 4)
            y = mx.fast.scaled_dot_product_attention(parts[0], parts[1], parts[2], scale=(d // HEADS) ** -0.5, mask=mask)
            x = x + self.out(y.transpose(0, 2, 1, 3).reshape(a, w, d))
            return x + self.down(nn.gelu(self.up(self.n2(x))))

    class Heart(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = [MlxBlock() for _ in range(LAYERS)]

        def __call__(self, x, mask):
            for block in self.blocks:
                x = block(x, mask)
            return x

    def heart(kind, compiled):
        mx.random.seed(1)
        model = Heart()
        weights = model.parameters()
        x = mx.random.normal((m, PLACES, WIDE))
        mask = (mx.arange(PLACES) < mx.random.randint(PLACES // 2, PLACES + 1, (m, 1)))[:, None, None, :]
        mx.eval(weights, x, mask)

        def loss(weights, x, mask):
            model.update(tree_map(lambda p: p.astype(kind), weights))  # the weights themselves stay 32-bit, as in PyTorch
            return model(x.astype(kind), mask).astype(mx.float32).square().mean()
        slope = mx.value_and_grad(loss)
        if compiled:
            slope = mx.compile(slope)
        last = []

        def step():
            last[:] = [slope(weights, x, mask)]
            mx.eval(last)
        took = best(step, 2 * seconds)
        fine = all(mx.isfinite(g).all().item() for _, g in tree_flatten(last[0][1]))
        return f"{m / took:9,.0f} decisions per second" + ("" if fine else "  (gave broken numbers!)")

    print("2. heart of card-by-card, MLX")
    for label, kind in kinds.items():
        attempt(label, lambda: heart(kind, False))
    attempt("bf16, compiled", lambda: heart(mx.bfloat16, True))
    attempt("fp16, compiled", lambda: heart(mx.float16, True))


def by_hand(q, k, v, attn_mask=None):
    """The same attention, written out."""
    s = (q @ k.transpose(-2, -1)).float() * q.shape[-1] ** -0.5
    return s.masked_fill(~attn_mask, -1e9).softmax(-1).to(v.dtype) @ v


def whole_part(device, small):
    batch, seconds = (64, 0.2) if small else (2048, 3)
    print("3. the whole card-by-card design, PyTorch")
    ready = F.scaled_dot_product_attention

    def whole(kind=torch.bfloat16, budget=CardByCard.budget, attention=ready):
        torch.manual_seed(1)
        F.scaled_dot_product_attention = attention
        try:
            net = CardByCard(speed.INFO).to(device)
            parts = speed.pieces(batch, speed.INFO, device, budget)

            def step():
                net.zero_grad(set_to_none=True)
                for b in parts:
                    with torch.autocast(device, kind, enabled=kind != torch.float32):
                        scores, value, win = net(b)
                    logs = torch.log_softmax(scores, -1)
                    ((-logs[:, 0] + net.value_loss(value, b["returns"]) + F.binary_cross_entropy_with_logits(win, b["returns"], reduction="none")).sum() / batch).backward()
                speed.wait(device)
            took = best(step, seconds)
            fine = all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
            return f"{batch / took:9,.0f} decisions per second" + ("" if fine else "  (gave broken numbers!)")
        finally:
            F.scaled_dot_product_attention = ready

    attempt("as it is now (bf16)", whole)
    attempt("32-bit", lambda: whole(torch.float32))
    if "fp16" in KINDS:
        attempt("fp16", lambda: whole(torch.float16))
    attempt("attention written out", lambda: whole(attention=by_hand))
    attempt("pieces a quarter of the size", lambda: whole(budget=CardByCard.budget // 4))
    attempt("pieces twice the size", lambda: whole(budget=CardByCard.budget * 2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--small", action="store_true", help="tiny sizes, only to see that everything runs")
    a = p.parse_args()
    print(f"{platform.system()} {platform.machine()}, PyTorch {torch.__version__}, on {a.device}", flush=True)
    if a.device == "cpu":
        KINDS.pop("fp16")  # ordinary processors crawl with it
    torch_part(a.device, a.small)
    mlx_part(a.small)
    whole_part(a.device, a.small)


if __name__ == "__main__":
    main()
