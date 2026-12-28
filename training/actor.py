"""Lets a model on the graphics card choose for many games at once. The memory layout must match src/SimHost/Remote.cs."""
import ctypes
import mmap
import os
import threading
import time

import numpy as np
import torch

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
kernel = ctypes.WinDLL("kernel32", use_last_error=True)
kernel.CreateSemaphoreW.restype = kernel.CreateEventW.restype = ctypes.c_void_p
kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
kernel.SetEvent.argtypes = [ctypes.c_void_p]
kernel.CloseHandle.argtypes = [ctypes.c_void_p]


class Actor:
    def __init__(self, slots, info):
        self.name, self.slots = f"sim-{os.getpid()}-{time.time_ns() % 10**9}", slots
        self.fields, at = [], HEAD
        for name, group, size, whole in FIELDS:
            size = info[size] if isinstance(size, str) else size
            self.fields.append((name, group, size, whole, at))
            at += size * (ROOM[group] if group else 1)
        self.answer, numbers = at, at + ROOM["options"] + 2
        self.memory = mmap.mmap(-1, SLOTS_AT + slots * numbers * 4, tagname=self.name)
        self.state = np.frombuffer(self.memory, np.int32, slots)
        self.ints = np.frombuffer(self.memory, np.int32, slots * numbers, SLOTS_AT).reshape(slots, numbers)
        self.floats = self.ints.view(np.float32)
        self.ready = kernel.CreateSemaphoreW(None, 0, 1 << 20, f"{self.name}-ready")
        self.go = [kernel.CreateEventW(None, False, False, f"{self.name}-go{i}") for i in range(slots)]
        self.net, self.stopping, self.problem = None, False, None
        self.batches = self.answered = 0
        self.busy = 0.0
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        try:
            while not self.stopping:
                if kernel.WaitForSingleObject(self.ready, 50) == 0:
                    who = np.flatnonzero(self.state.copy())  # a copy, because games keep raising their hands meanwhile
                    if len(who):
                        began = time.perf_counter()
                        self._answer(who)
                        self.busy += time.perf_counter() - began
                        self.batches += 1
                        self.answered += len(who)
        except Exception as e:  # noqa: BLE001 - the trainer reports it
            self.problem = e
            print(f"the graphics card player stopped: {e!r}", flush=True)
            os._exit(1)  # better a clear end than games waiting for an answer that never comes

    def batch(self, rows):
        """Rows of slots as one padded batch on the graphics card, sent over in one piece."""
        counts = self.ints[rows, :8]
        widths = {g: max(1, int(w)) for g, w in zip(WHICH, counts.max(0))}
        flat = torch.from_numpy(np.concatenate([self.ints[rows, at:at + size * (widths[group] if group else 1)] for _, group, size, _, at in self.fields] + [counts], 1)).cuda(non_blocking=True)
        n, out, at = len(rows), {}, 0
        counts = flat[:, -8:]
        masks = {g: torch.arange(widths[g], device="cuda") < counts[:, i:i + 1] for i, g in enumerate(WHICH)}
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

    def _answer(self, who):
        net = self.net
        with torch.no_grad():
            b = self.batch(who)
            with torch.autocast("cuda", torch.bfloat16):
                scores, value, win = net(b)
            out = torch.cat([scores, net.value_of(value).unsqueeze(1), win.sigmoid().unsqueeze(1)], 1).cpu().numpy()
        self.floats[who, self.answer:self.answer + scores.shape[1]] = out[:, :-2]
        self.floats[who, self.answer + ROOM["options"]:self.answer + ROOM["options"] + 2] = out[:, -2:]
        self.state[who] = 0
        for i in who:
            kernel.SetEvent(self.go[i])

    def stop(self):
        self.stopping = True
        self.thread.join(5)
        for h in [self.ready, *self.go]:
            kernel.CloseHandle(h)