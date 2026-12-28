# Learning on a Mac

The card-by-card design (`nets.CardByCard`) in Apple's MLX, plus a regrouping of the decisions. The files elsewhere in `training/` are unchanged.

- `cards_mlx.py`: the same model with the same weights, by the same names as in PyTorch. Also one learning step exactly as `speed.measure` does it: the losses, gradients clipped to 1, and `torch.optim.Adam`.
- `regroup.py`: the same decisions, sorted by how many places they really fill and cut into smaller pieces. `rounded=True` gives fixed shapes, so that MLX reuses its compiled code from step to step.
- `check.py`: same answers as PyTorch. Same loss and gradients with fixed shapes. 300 learning steps side by side.
- `bench.py`: the speed test, on the decisions `speed.pieces(4096)` gives after seed 1.

Needs `mlx` (`pip install mlx`) next to PyTorch and numpy. Run from the repository root:

    python training/mac/check.py
    python training/mac/bench.py

On an M5 Pro with 64 GB (two runs of 30 seconds each):

| | decisions per second |
|---|---|
| card-by-card, PyTorch as in speed.py | 2,410 / 2,425 |
| card-by-card, PyTorch, regrouped, 4,000 places a piece | 3,444 / 3,482 |
| card-by-card, MLX, regrouped | 4,903 / 4,959 |
| card-by-card, MLX, fixed shapes, new decisions each step | 4,551 / 4,603 |
| summary, PyTorch as in speed.py | 13,803 / 13,903 |
| summary, PyTorch, 12,500 places a piece | 19,126 / 19,219 |

## follow.py: designs.py follow, learning in MLX

Learns the card-by-card design from the games a training keeps (`train.py --lessons`), exactly as `designs.py follow cards` does, but about twice as fast on a Mac (4,000 against 2,000 decisions per second next to a running training). Same folder (`lab/runs/follow-cards`) and same save file, so either program goes on where the other stopped. Stops with a file STOP in that folder.

    python training/mac/follow.py --lessons lab/runs/regent/lessons --teacher lab/runs/regent/latest.pt --load 0.5
    python training/mac/follow.py --lessons lab/runs/regent/lessons --teacher lab/runs/regent/latest.pt --check

`--check` takes one learning step from the save in PyTorch and in MLX: MLX in 32-bit matches PyTorch exactly, and MLX bf16 is as far from the exact step (about 2%) as PyTorch's own bf16.
