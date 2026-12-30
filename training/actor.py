"""Lets a model on the graphics card choose for many games at once. The memory layout must match src/SimHost/Remote.cs.
On Windows: named shared memory and named signals, with NVIDIA's card. Elsewhere (a Mac): the shared memory is a file,
each side watches the slots' states (1 = a question waits, 0 = answered), and the model runs on the Mac's graphics chip."""
import atexit
import ctypes
import mmap
import os
import select
import threading
import time

import tempfile

import numpy as np
import torch

from train import best_device

HEAD, SLOTS_AT = 16, 4096
ROOM = dict(cards=160, enemies=16, relics=80, powers=80, piles=320, options=320, words=32, links=640)
WHICH = list(ROOM)  # the order of the counts
FIELDS = [  # name, what it counts, numbers per entry, whole numbers?
    ("card_ids", "cards", 1, 1), ("card_marks", "cards", 1, 1), ("enemy_ids", "enemies", 1, 1), ("relic_ids", "relics", 1, 1), ("power_owners", "powers", 1, 1), ("power_ids", "powers", 1, 1),
    ("pile_kinds", "piles", 1, 1), ("pile_cards", "piles", 1, 1), ("pile_marks", "piles", 1, 1), ("option_kinds", "options", 1, 1), ("option_words", "options", 1, 1), ("option_relics", "options", 1, 1),
    ("option_enemies", "options", 1, 1), ("words", "words", 1, 1), ("link_options", "links", 1, 1), ("link_cards", "links", 1, 1), ("globals", None, "globalSize", 0),
    ("card_data", "cards", "cardSize", 0), ("enemy_data", "enemies", "enemySize", 0), ("power_amounts", "powers", 1, 0), ("relic_amounts", "relics", 1, 0), ("option_data", "options", "optionSize", 0),
]
MASKS = dict(card_mask="cards", enemy_mask="enemies", relic_mask="relics", power_mask="powers", pile_mask="piles", option_mask="options", word_mask="words", link_mask="links")
WINDOWS = os.name == "nt"
DEVICE = best_device()
if WINDOWS:
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateSemaphoreW.restype = kernel.CreateEventW.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel.SetEvent.argtypes = [ctypes.c_void_p]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
else:
    # Between processes on different cores, plain writes may become visible in another order. This keeps them in order.
    # Only made for the Mac. (Intel processors keep the order anyway; Linux on ARM would need a barrier of its own.)
    barrier = ctypes.CDLL("/usr/lib/libSystem.B.dylib").OSMemoryBarrier if os.uname().sysname == "Darwin" else (lambda: None)


def leftovers(folder):
    """Removes the memory files and pipes of trainers that ended without cleaning up (killed, or os._exit)."""
    for name in os.listdir(folder):
        if not name.startswith("sim-") or ".mem" not in name:
            continue
        try:
            os.kill(int(name.split("-")[1]), 0)  # that trainer still runs: leave its files alone
        except ProcessLookupError:
            os.unlink(os.path.join(folder, name))
        except (ValueError, PermissionError, OSError):
            pass


class Actor:
    def __init__(self, slots, info):
        self.name, self.slots = f"sim-{os.getpid()}-{time.time_ns() % 10**9}", slots
        self.fight_at = info.get("inFightAt")
        self.fields, at = [], HEAD
        for name, group, size, whole in FIELDS:
            size = info[size] if isinstance(size, str) else size
            self.fields.append((name, group, size, whole, at))
            at += size * (ROOM[group] if group else 1)
        self.answer, numbers = at, at + ROOM["options"] + 2
        size = SLOTS_AT + slots * numbers * 4
        if WINDOWS:
            self.memory = mmap.mmap(-1, size, tagname=self.name)
        else:  # a file the game copies open by its path, which they are given as the name
            leftovers(tempfile.gettempdir())
            self.name = os.path.join(tempfile.gettempdir(), self.name + ".mem")
            with open(self.name, "wb") as f:
                f.truncate(size)
            with open(self.name, "r+b") as f:
                self.memory = mmap.mmap(f.fileno(), size)
            # Signals as pipes, held open at both ends here, so that the game copies can open them without waiting.
            self.pipes = [f"{self.name}.ready", *(f"{self.name}.go{i}" for i in range(slots))]
            for path in self.pipes:
                if os.path.exists(path):
                    os.unlink(path)
                os.mkfifo(path)
            self.ready_fd = os.open(self.pipes[0], os.O_RDWR)
            self.go_fds = [os.open(path, os.O_RDWR) for path in self.pipes[1:]]
            self.waiting = select.poll()  # poll, not select: it has no limit on the file numbers
            self.waiting.register(self.ready_fd, select.POLLIN)
            atexit.register(self._remove_files)  # also when the trainer ends without stop()
        self.state = np.frombuffer(self.memory, np.int32, slots)
        self.ints = np.frombuffer(self.memory, np.int32, slots * numbers, SLOTS_AT).reshape(slots, numbers)
        self.floats = self.ints.view(np.float32)
        if WINDOWS:
            self.ready = kernel.CreateSemaphoreW(None, 0, 1 << 20, f"{self.name}-ready")
            self.go = [kernel.CreateEventW(None, False, False, f"{self.name}-go{i}") for i in range(slots)]
        self.net, self.stopping, self.problem = None, False, None
        self.half = True  # bfloat16 on the graphics card, as in training; off for exact checks
        # On a Mac, with a model that answers in MLX: wait at most this many seconds for the games answered last to ask again,
        # so that more questions are answered together (see _answer). 0: answer whoever waits, as before.
        self.gather, self.expect, self.released = 0.0, 0.0, 0.0
        self.batches = self.answered = 0
        self.busy = 0.0
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        try:
            if not WINDOWS and os.uname().sysname == "Darwin":
                # The game copies run at a lower priority; this thread should stay on the performance cores.
                ctypes.CDLL("/usr/lib/libSystem.B.dylib").pthread_set_qos_class_self_np(0x21, 0)  # QOS_CLASS_USER_INTERACTIVE
            while not self.stopping:
                if WINDOWS:
                    if kernel.WaitForSingleObject(self.ready, 50) != 0:
                        continue
                    # Every question adds one to the counter, but a batch answers many: take the rest off too, before reading the states.
                    # Otherwise the counter reaches its end (after 6 minutes at 2,900 questions/s), and the games break.
                    while kernel.WaitForSingleObject(self.ready, 0) == 0:
                        pass
                    who = np.flatnonzero(self.state.copy())  # a copy, because games keep raising their hands meanwhile
                else:
                    if not self.waiting.poll(50):
                        continue
                    os.read(self.ready_fd, 65536)  # every waiting byte: the states say who asks
                    who = np.flatnonzero(self.state.copy())
                    until = self.released + self.gather
                    while len(who) < self.expect and time.perf_counter() < until:  # looking again and again: a sleep would be too coarse
                        who = np.flatnonzero(self.state.copy())
                    barrier()  # the questions were written before their states: read them only after reading the states
                if len(who):
                    began = time.perf_counter()
                    self.batches += self._answer(who)
                    self.busy += time.perf_counter() - began
                    self.answered += len(who)
        except Exception as e:  # noqa: BLE001 - the trainer reports it
            self.problem = e
            print(f"the graphics card player stopped: {e!r}", flush=True)
            os._exit(1)  # better a clear end than games waiting for an answer that never comes

    def batch(self, rows):
        """Rows of slots as one padded batch on the graphics card, sent over in one piece."""
        counts = self.ints[rows, :8]
        widths = {g: max(1, int(w)) for g, w in zip(WHICH, counts.max(0))}
        flat = torch.from_numpy(np.concatenate([self.ints[rows, at:at + size * (widths[group] if group else 1)] for _, group, size, _, at in self.fields] + [counts], 1)).to(DEVICE, non_blocking=True)
        n, out, at = len(rows), {}, 0
        counts = flat[:, -8:]
        masks = {g: torch.arange(widths[g], device=DEVICE) < counts[:, i:i + 1] for i, g in enumerate(WHICH)}
        for name, group, size, whole, _ in self.fields:
            wide = size * (widths[group] if group else 1)
            x = flat[:, at:at + wide]
            at += wide
            x = x.long() if whole else x.contiguous().view(torch.float32)
            if group:
                x = x.reshape(n, widths[group], size) * masks[group].unsqueeze(-1) if size > 1 else x * masks[group]
            out[name] = x
        for name, group in MASKS.items():
            out[name] = masks[group].float()
        return out

    def batch_numpy(self, rows):
        """The same batch as batch(), as numpy arrays, for a model outside PyTorch (training/mac/brain_mlx.py)."""
        counts = self.ints[rows, :8]
        widths = {g: max(1, int(w)) for g, w in zip(WHICH, counts.max(0))}
        masks = {g: np.arange(widths[g]) < counts[:, i:i + 1] for i, g in enumerate(WHICH)}
        n, out = len(rows), {}
        for name, group, size, whole, at in self.fields:
            x = self.ints[rows, at:at + size * (widths[group] if group else 1)]
            x = x.copy() if whole else x.view(np.float32).copy()
            if group:
                x = x.reshape(n, widths[group], size) * masks[group][..., None] if size > 1 else x * masks[group]
            out[name] = x
        for name, group in MASKS.items():
            out[name] = masks[group].astype(np.float32)
        return out

    def sizes(self, rows):
        """The places each question fills in the bigger design (nets.CardByCard): the state, its options, cards, enemies, relics,
        words and pile cards; in a fight the deck is left out."""
        counts = self.ints[rows, :8]
        piles = counts[:, 4]
        if self.fight_at is not None:
            where = {name: at for name, _, _, _, at in self.fields}
            widest = max(1, int(piles.max()))
            kinds = self.ints[rows, where["pile_kinds"]:where["pile_kinds"] + widest]
            deck = ((kinds == 4) & (np.arange(widest) < piles[:, None])).sum(1)
            piles = piles - deck * (self.floats[rows, where["globals"] + self.fight_at] > 0)
        return 1 + counts[:, [0, 1, 2, 5, 6]].sum(1) + piles

    def _answer(self, who):
        """Answers the waiting questions and lets their games go on. Returns how often the model was called for it."""
        net = self.net
        if hasattr(net, "answer"):  # a model outside PyTorch
            # Similar sizes together: a batch is as wide as its widest question, so one long question would slow all the short ones.
            order = who[np.argsort(self.sizes(who), kind="stable")]
            parts = np.array_split(order, net.parts(len(who)))
            for part in parts:
                rows = np.concatenate([part, np.full(net.padded(len(part)) - len(part), part[0])])  # padded to a size it has compiled code for
                scores, value, win = net.answer(self.batch_numpy(rows))
                k = len(part)
                self.floats[part, self.answer:self.answer + scores.shape[1]] = scores[:k]
                self.floats[part, self.answer + ROOM["options"]] = value[:k]
                self.floats[part, self.answer + ROOM["options"] + 1] = win[:k]
                self._release(part)  # these games go on while the longer questions are answered
            # Most of the games released last will ask again within a millisecond; those released before them may wait already.
            self.expect, self.released = min(self.slots, np.count_nonzero(self.state) + 0.9 * len(part)), time.perf_counter()
            return len(parts)
        with torch.no_grad():
            b = self.batch(who)
            with torch.autocast(DEVICE, torch.bfloat16, enabled=self.half):
                scores, value, win = net(b)
            out = torch.cat([scores, net.value_of(value).unsqueeze(1), win.sigmoid().unsqueeze(1)], 1).cpu().numpy()
        self.floats[who, self.answer:self.answer + scores.shape[1]] = out[:, :-2]
        self.floats[who, self.answer + ROOM["options"]:self.answer + ROOM["options"] + 2] = out[:, -2:]
        self._release(who)
        return 1

    def _release(self, who):
        """The games wait for their answers: let them go on."""
        if WINDOWS:
            self.state[who] = 0
            for i in who:
                kernel.SetEvent(self.go[i])
        else:
            barrier()  # the answers first, then the states, then the bytes that wake the games
            self.state[who] = 0
            barrier()
            for i in who:
                os.write(self.go_fds[i], b"\x01")

    def stop(self):
        self.stopping = True
        self.thread.join(5)
        if self.thread.is_alive():  # still answering: closing its signals now could end the whole trainer
            print("the graphics card player did not stop in time; its signals stay open", flush=True)
            return
        if WINDOWS:
            for h in [self.ready, *self.go]:
                kernel.CloseHandle(h)
        else:
            for fd in [self.ready_fd, *self.go_fds]:
                os.close(fd)
            self._remove_files()

    def _remove_files(self):
        for path in [self.name, *self.pipes]:
            if os.path.exists(path):
                os.unlink(path)