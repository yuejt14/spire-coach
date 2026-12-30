"""The bigger design answering the game copies' questions in Apple's MLX, for training/actor.py on a Mac.
PyTorch on the Mac's graphics chip spends most of each answer on overhead (about 22 ms a trip for 20 questions);
MLX runs the same model with compiled layers.

    actor.net = MlxBrain(torch_net, info)     instead of a PyTorch model

The answers are those of cards_mlx.Cards, the same model as nets.CardByCard (checked by training/mac/check.py)."""
import os
import sys

import mlx.core as mx
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cards_mlx import BF16, Cards, from_torch  # noqa: E402

# Batches are padded up to these sizes, and the places to a multiple of WIDTH_STEP, so the compiled layers are reused.
SIZES = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256)
WIDTH_STEP = 16
PART = 32  # questions a group, about


class MlxBrain:
    def __init__(self, torch_net, info, half=True, weights=None):
        """weights: MLX weights by name (as a learner in MLX keeps them) instead of a PyTorch model."""
        self.info, self.half = info, half
        self.model = Cards(info, fast=half, compile_stack=True)
        self.w = dict(weights) if weights is not None else from_torch(torch_net)
        if half:  # weights that only enter multiplications in bf16 can be kept in bf16 (as Learner.cast_once does)
            self.w = {k: v.astype(BF16) if self.model.multiplied(k) else v for k, v in self.w.items()}
        mx.eval(self.w, self.model.steps)  # everything made here is worked out here, not later in the answering thread
        self.stream = None  # made in the thread that answers: MLX keeps its work queues per thread

    from_torch = staticmethod(from_torch)  # for a caller that holds its weights in a PyTorch model (helper.py)

    def load(self, weights):
        """New weights for the next answers. The compiled code stays (it takes the weights as an input), so no warming up again.
        One reference is swapped, so an answer in progress finishes with the old weights."""
        w = {k: v.astype(BF16) if self.half and self.model.multiplied(k) else v for k, v in weights.items()}
        mx.eval(w)
        self.w = w

    @staticmethod
    def padded(n):
        return next((s for s in SIZES if s >= n), n)

    @staticmethod
    def parts(n):
        """Into how many groups of similar size n waiting questions are split (actor.py). Each group costs a trip to the
        graphics chip, and saves the short questions from being padded to the longest."""
        return max(1, round(n / PART))

    def width(self, b):
        """slots_for, worked out on the processor from the numpy batch: no wait for the graphics chip before the model runs."""
        fight = b["globals"][:, self.info["inFightAt"]] > 0
        in_pile = b["pile_mask"] * ~((b["pile_kinds"] == 4) & fight[:, None])
        real = 1 + sum(b[f"{g}_mask"].sum(1) for g in ("option", "card", "enemy", "relic", "word")) + in_pile.sum(1)
        total = 1 + sum(b[f"{g}_mask"].shape[1] for g in ("option", "card", "enemy", "relic", "word", "pile"))
        return min(total, -(-max(1, int(real.max())) // WIDTH_STEP) * WIDTH_STEP)

    def answer(self, b):
        """b: one padded batch as numpy arrays (Actor.batch_numpy). Gives scores, expected value and win chance as numpy."""
        if self.stream is None:
            self.stream = mx.new_stream(mx.gpu)
        with mx.stream(self.stream):
            x = {k: mx.array(v) for k, v in b.items()}
            slots = mx.zeros((self.width(b),), dtype=mx.int8)
            scores, value, win = self.model(self.w, x, slots)
            value = (mx.softmax(value, axis=-1) * self.model.steps).sum(-1)
            win = mx.sigmoid(win)
            mx.eval(scores, value, win)
        return np.array(scores), np.array(value), np.array(win)
