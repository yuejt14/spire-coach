"""The card-by-card design (nets.CardByCard) in Apple's MLX, for learning on a Mac.
Same layers, same weights (by the same names as in PyTorch), same inputs and outputs; only the maths runs in MLX.
The weights stay 32-bit; with fast=True the multiplications run in bf16, as torch.autocast does."""
import math

import mlx.core as mx
import numpy as np

from nets import BINS, HIGH, LOW, PILES

F32, BF16 = mx.float32, mx.bfloat16


def cap_cache(gb=8):
    """MLX keeps the graphics chip's memory it no longer needs, to use it again, and by default up to almost all of the
    Mac's memory. The many shapes of this model's pieces fill that within the hour (51 GB were measured), the Mac starts to
    swap, and everything on it slows down. 8 GB cost no speed in a test; 1 GB cost about 4%."""
    mx.set_cache_limit(int(gb * (1 << 30)))


cap_cache()  # for every program that uses this model; selfplay.py --cache-gb sets another


def from_torch(net):
    """The weights of a PyTorch model, by name, as 32-bit MLX arrays."""
    return {k: mx.array(v.detach().float().cpu().numpy()) for k, v in net.state_dict().items() if not k.endswith("steps")}


def to_torch(weights, net):
    """Put MLX weights back into a PyTorch model."""
    import torch
    net.load_state_dict({k: torch.from_numpy(np.array(v)) for k, v in weights.items()}, strict=False)


def inputs(b):
    """A piece of decisions from PyTorch, as MLX arrays."""
    return {k: mx.array(v.cpu().numpy()) for k, v in b.items()}


class Cards:
    def __init__(self, info, d=256, layers=6, heads=8, fast=True, stream=F32, compile_stack=False):
        """stream: the format of what flows from layer to layer. 32-bit as in PyTorch with autocast; bf16 is quicker but rounds more.
        compile_stack: compile only the layers (their shape depends on the number of decisions and places alone, so the compiled
        code is reused from step to step); the parts before and after them run uncompiled."""
        self.info, self.d, self.layers, self.heads = info, d, layers, heads
        self.kind = BF16 if fast else F32
        self.stream = stream
        self.steps = mx.linspace(LOW, HIGH, BINS)
        self.stack = mx.compile(self.run_stack) if compile_stack else self.run_stack

    def run_stack(self, w, x, mask):
        for i in range(self.layers):
            x = self.block(w, i, x, mask[:, None, None, :])
        return self.norm(w, "norm", x)

    # --- pieces of the model, written like in nets.py
    def linear(self, w, name, x, bias=True):
        """x @ weight.T + bias, multiplied in self.kind. The weights may already come in self.kind (see Learner.cast_once)."""
        k = self.kind
        y = x.astype(k) @ w[name + ".weight"].astype(k).T
        return y + w[name + ".bias"].astype(k) if bias else y

    def multiplied(self, name):
        """Weights that only ever enter a multiplication in self.kind, so a copy in self.kind gives the same answers."""
        return name.endswith(".weight") and not any(name.startswith(t) for t in ("cards.", "marks.", "powers.", "monsters.", "relics.", "words.", "kind.", "option_kind.", "pile_kind.", "norm.")) and ".n1." not in name and ".n2." not in name

    @staticmethod
    def norm(w, name, x):
        return mx.fast.layer_norm(x.astype(F32), w[name + ".weight"], w[name + ".bias"], 1e-5)

    @staticmethod
    def look(w, cards, marks):
        return w["cards.weight"][cards] + w["marks.weight"][marks] * (marks > 0)[..., None]

    @staticmethod
    def amount(table, ids, amounts):
        e = table[ids]
        half = e.shape[-1] // 2
        return e[..., :half] + e[..., half:] * amounts[..., None]

    @staticmethod
    def pool(at, values, size):
        """scatter_add along the places: out[i, at[i, j]] += values[i, j], as one small multiplication."""
        onehot = (at[..., None] == mx.arange(size)).astype(values.dtype)
        return onehot.swapaxes(1, 2) @ values

    @staticmethod
    def picked(table, at):
        return mx.take_along_axis(table, at[..., None], axis=1)

    def block(self, w, i, x, mask):
        p = f"blocks.{i}."
        n, width, d = x.shape
        h = self.heads
        q, k, v = self.linear(w, p + "qkv", self.norm(w, p + "n1", x), bias=False).reshape(n, width, 3, h, d // h).transpose(2, 0, 3, 1, 4)
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=(d // h) ** -0.5, mask=mask)
        x = x + self.linear(w, p + "out", a.transpose(0, 2, 1, 3).reshape(n, width, d), bias=False).astype(self.stream)
        up = self.linear(w, p + "up", self.norm(w, p + "n2", x))
        return x + self.linear(w, p + "down", gelu(up)).astype(self.stream)

    def __call__(self, w, b, slots):
        """slots: any array as long as the widest decision of the piece; only its length is used."""
        width = slots.shape[0]
        owned = self.pool(b["power_owners"], self.amount(w["powers.weight"], b["power_ids"], b["power_amounts"]) * b["power_mask"][..., None], 1 + b["enemy_ids"].shape[1])
        look = self.look(w, b["pile_cards"], b["pile_marks"])
        fight = b["globals"][:, self.info["inFightAt"]] > 0
        piles = self.pool(b["pile_kinds"], look * (0.2 * b["pile_mask"])[..., None], PILES)
        state = self.linear(w, "state", b["globals"]) + owned[:, 0] + self.linear(w, "piles", piles.reshape(len(piles), -1)) + w["kind.weight"][0]
        c = self.look(w, b["card_ids"], b["card_marks"]) + self.linear(w, "card", b["card_data"])
        m = w["monsters.weight"][b["enemy_ids"]] + owned[:, 1:] + self.linear(w, "enemy", b["enemy_data"])
        o = w["option_kind.weight"][b["option_kinds"]] + self.linear(w, "option", b["option_data"]) + w["words.weight"][b["option_words"]] * (b["option_words"] > 0)[..., None]
        o = o + self.amount(w["relics.weight"], b["option_relics"], mx.zeros(b["option_mask"].shape)) * (b["option_relics"] > 0)[..., None]
        o = o + self.linear(w, "about_enemy", self.picked(m, mx.maximum(b["option_enemies"], 0)), bias=False) * (b["option_enemies"] >= 0)[..., None]
        about = self.linear(w, "about_card", self.picked(c, b["link_cards"]), bias=False) * b["link_mask"][..., None]
        o = o + self.pool(b["link_options"], about.astype(F32), o.shape[1])
        in_pile = b["pile_mask"] * ~((b["pile_kinds"] == 4) & fight[:, None])
        kind = w["kind.weight"]
        groups = [(state[:, None], mx.ones((len(state), 1))), (o + kind[1], b["option_mask"]), (c + kind[2], b["card_mask"]), (m + kind[3], b["enemy_mask"]),
                  (self.amount(w["relics.weight"], b["relic_ids"], b["relic_amounts"]) + kind[4], b["relic_mask"]), (w["words.weight"][b["words"]] + kind[5], b["word_mask"]),
                  (look + w["pile_kind.weight"][b["pile_kinds"]], in_pile)]
        x, mask = mx.concatenate([g[0].astype(F32) for g in groups], 1), mx.concatenate([g[1] for g in groups], 1) > 0
        # Close the gaps, as in nets.py: the filled places first, in their order; the options stay right behind the state.
        total = x.shape[1]
        order = mx.argsort(mx.where(mask, 0, total) + mx.arange(total), axis=1)[:, :width]
        x, mask = self.picked(x, order).astype(self.stream), mx.take_along_axis(mask, order, axis=1)
        x = self.stack({k: v for k, v in w.items() if k.startswith(("blocks.", "norm."))}, x, mask)
        s, n = x[:, 0], b["option_mask"].shape[1]
        places = mx.broadcast_to(mx.minimum(mx.arange(1, n + 1), width - 1), (len(x), n))
        o = self.picked(x, places)
        both = mx.concatenate([o, mx.broadcast_to(s[:, None], o.shape)], -1)
        scores = self.linear(w, "score2", gelu(self.linear(w, "score1", both)))[..., 0].astype(F32)
        j = gelu(self.linear(w, "judge", s))
        return mx.where(b["option_mask"] == 0, -1e9, scores), self.linear(w, "value", j).astype(F32), self.linear(w, "win", j)[..., 0].astype(F32)

    def value_loss(self, logits, returns):
        width = (HIGH - LOW) / (BINS - 1)
        edges = mx.linspace(LOW - width / 2, HIGH + width / 2, BINS + 1)
        heights = mx.erf((edges - mx.clip(returns, LOW, HIGH)[:, None]) / (0.75 * width * 2 ** 0.5))
        target = heights[:, 1:] - heights[:, :-1]
        return -(target / target.sum(-1, keepdims=True) * log_softmax(logits)).sum(-1)


def gelu(x):
    return x * (1 + mx.erf(x * 0.7071067811865476)) * 0.5


def log_softmax(x):
    x = x.astype(F32)
    return x - mx.logsumexp(x, axis=-1, keepdims=True)


def bce_with_logits(x, y):
    return mx.maximum(x, 0) - x * y + mx.log1p(mx.exp(-mx.abs(x)))


def losses(model, w, b, slots, per_step):
    """The losses of speed.measure for one piece, divided by the decisions of the whole step. 'keep' leaves out filler decisions."""
    scores, value, win = model(w, b, slots)
    logs = log_softmax(scores)
    entropy = -(mx.exp(logs) * logs * b["option_mask"]).sum(-1)
    each = -logs[:, 0] + model.value_loss(value, b["returns"]) + bce_with_logits(win, b["returns"]) - 0.01 * entropy
    if "keep" in b:
        each = each * b["keep"]
    return each.sum() / per_step


class Learner:
    """One learning step as in speed.measure: the gradients of all pieces added up, clipped to 1, and an Adam step (as torch.optim.Adam)."""

    def __init__(self, model, weights, per_step, lr=1e-5, betas=(0.9, 0.999), eps=1e-8, clip=1.0, compiled=True, cast_once=True, eval_every=8):
        """compiled: compile each piece's whole learning work (fastest, but compiled anew for every new combination of widths);
        False when the model compiles only its layers (compile_stack). eval_every: compute this many pieces at a time."""
        self.model, self.w, self.per_step, self.eval_every = model, weights, per_step, eval_every
        # The weights of the multiplications are turned into bf16 once a step instead of once a piece. Same answers:
        # their gradients are computed in bf16 either way, and are added up in 32-bit.
        self.cast = [k for k in weights if model.kind != F32 and model.multiplied(k)] if cast_once else []
        self.lr, self.betas, self.eps, self.clip, self.t = lr, betas, eps, clip, 0
        self.m = {k: mx.zeros_like(v) for k, v in weights.items()}
        self.v = {k: mx.zeros_like(v) for k, v in weights.items()}

        def first(w, b, slots):
            return mx.value_and_grad(lambda w: losses(model, w, b, slots, per_step))(w)

        def more(w, b, slots, total, grads):
            loss, g = first(w, b, slots)
            return total + loss, {k: grads[k] + g[k].astype(F32) for k in g}

        def start(w, b, slots):
            loss, g = first(w, b, slots)
            return loss, {k: v.astype(F32) for k, v in g.items()}

        def cast(w):
            return {k: (v.astype(model.kind) if k in self.cast else v) for k, v in w.items()}

        def update(w, grads, m, v, bc1, bc2):
            norm = mx.sqrt(sum((g.astype(F32) ** 2).sum() for g in grads.values()))
            scale = mx.minimum(self.clip / (norm + 1e-6), 1.0)
            b1, b2 = self.betas
            new_w, new_m, new_v = {}, {}, {}
            for k in w:
                g = grads[k] * scale
                new_m[k] = b1 * m[k] + (1 - b1) * g
                new_v[k] = b2 * v[k] + (1 - b2) * g * g
                new_w[k] = w[k] - (self.lr / bc1) * new_m[k] / (mx.sqrt(new_v[k]) / mx.sqrt(bc2) + self.eps)
            return new_w, new_m, new_v, norm

        wrap = mx.compile if compiled else (lambda f: f)
        self.first, self.more = wrap(start), wrap(more)
        self.update, self.cast_w = mx.compile(update), mx.compile(cast)

    def step(self, pieces):
        """pieces: list of (inputs, slots). Returns the summed loss and the gradient norm before clipping, both still unevaluated."""
        w = self.cast_w(self.w) if self.cast else self.w
        total, grads = self.first(w, *pieces[0])
        for i, (b, slots) in enumerate(pieces[1:], 1):
            total, grads = self.more(w, b, slots, total, grads)
            if i % self.eval_every == 0:
                mx.eval(total, grads)  # a few pieces at a time, so memory stays small
        self.t += 1
        b1, b2 = self.betas
        self.w, self.m, self.v, norm = self.update(self.w, grads, self.m, self.v, mx.array(1 - b1 ** self.t), mx.array(1 - b2 ** self.t))
        mx.eval(self.w, self.m, self.v, total, norm)
        return total, norm, grads


def slots_for(b, in_fight_at, step=1):
    """The widest real length of a piece, rounded up to step, as the length of an array (so compiled code is chosen by it).
    Widths with more places than the piece has stay correct: the extra places are empty and left out of the attention."""
    fight = b["globals"][:, in_fight_at] > 0
    in_pile = b["pile_mask"] * ~((b["pile_kinds"] == 4) & fight[:, None])
    real = 1 + sum(b[f"{g}_mask"].sum(1) for g in ("option", "card", "enemy", "relic", "word")) + in_pile.sum(1)
    total = 1 + sum(b[f"{g}_mask"].shape[1] for g in ("option", "card", "enemy", "relic", "word", "pile"))
    return mx.zeros((min(total, -(-max(1, int(real.max().item())) // step) * step),), dtype=mx.int8)


assert math.isclose(0.7071067811865476, 2 ** -0.5)
