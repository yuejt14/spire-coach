"""Starts copies of the practice environment and talks to them."""
import ctypes
import json
import os
import platform
import shutil
import struct
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parent.parent / "lab"
OWN = LAB.parent / "runtime" / "dotnet" / "dotnet.exe"  # helper folders bring their own
WINDOWS = os.name == "nt"
if WINDOWS:
    DOTNET = str(OWN) if OWN.exists() else r"C:\Program Files\dotnet\dotnet.exe"
else:  # a Mac: .NET 9 from Homebrew (brew install dotnet@9), which the game copies need; a newer .NET alone does not run them
    DOTNET = os.environ.get("SIM_DOTNET") or next((p for p in ("/opt/homebrew/opt/dotnet@9/bin/dotnet", "/usr/local/opt/dotnet@9/bin/dotnet") if Path(p).exists()), None) or shutil.which("dotnet") or "dotnet"
# The Windows game's own files are marked for Intel and AMD processors. On an Apple chip the game copies load a copy in which
# only that mark is changed (see move.py take-game); the fingerprint is still taken from the files as they came.
ARM_GAME = LAB / "game-arm64"
GAME = ARM_GAME if platform.machine().lower() in ("arm64", "aarch64") and ARM_GAME.exists() else LAB / "game"
INTS = ["counts", "card_ids", "card_marks", "enemy_ids", "relic_ids", "power_owners", "power_ids", "pile_kinds", "pile_cards", "pile_marks",
        "option_kinds", "option_words", "option_relics", "option_enemies", "words", "link_options", "link_cards", "actions"]
FLOATS = ["globals", "card_data", "enemy_data", "power_amounts", "relic_amounts", "option_data", "log_probs", "values", "advantages", "returns", "win_returns"]
RESULT = ["won", "act", "floor", "fights_won", "fight_decisions", "run_decisions", "ascension", "deck", "relics", "potions"]
PATIENCE = 300  # seconds without an answer before a worker counts as stuck
# For experiments: SIM_BUILD=-rest takes the game copies from lab/SimHostRun-rest and lab/SimHostGpu-rest, so that a changed
# game side can be tried while lab/SimHostRun and lab/SimHostGpu, which the helpers must match, stay as they are.
BUILD = os.environ.get("SIM_BUILD", "")


def save_power(process):
    """The same as "Efficiency mode" in the Task Manager: Windows runs the program at lower clock speeds, so the cooler stays quieter."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    state = (ctypes.c_uint32 * 3)(1, 1, 1)  # version, which setting, on
    if not kernel.SetProcessInformation(ctypes.c_void_p(int(process._handle)), 4, ctypes.byref(state), ctypes.sizeof(state)):
        print(f"low-power mode was refused ({ctypes.get_last_error()})", flush=True)


_family = None


def tie(process):
    """Windows closes the game copies when this program ends, even if it was killed. Otherwise they would play on forever.
    Elsewhere a game copy ends by itself once this program is gone: its input closes, which it takes as the order to stop."""
    global _family
    if not WINDOWS:
        return
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = ctypes.c_void_p
    if _family is None:
        job = ctypes.c_void_p(kernel.CreateJobObjectW(None, None))
        rules = (ctypes.c_byte * 144)()  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        ctypes.c_uint32.from_buffer(rules, 16).value = 0x2000  # close them together with the job
        if not kernel.SetInformationJobObject(job, 9, rules, len(rules)):
            print(f"game copies may stay open ({ctypes.get_last_error()})", flush=True)
        _family = job
    if not kernel.AssignProcessToJobObject(_family, ctypes.c_void_p(int(process._handle))):
        print(f"a game copy may stay open ({ctypes.get_last_error()})", flush=True)


class Worker:
    def __init__(self, number, name="", quiet=False, actor=None):
        env = dict(os.environ, SIM_GAME_DIR=str(GAME), DOTNET_gcServer="0", DOTNET_TieredPGO="1")
        self.log = open(LAB / "logs" / f"{name}worker{number}.log", "a")
        # Below normal priority keeps the computer usable while it trains.
        # With an actor, the model on the graphics card chooses instead of the one inside the game copy.
        command = [str(LAB / f"SimHostRun{BUILD}/bin/Release/net9.0/SimHost.dll"), "worker"] if actor is None else [str(LAB / f"SimHostGpu{BUILD}/bin/Release/net9.0/SimHost.dll"), "worker", actor.name, str(number)]
        lower = dict(creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS) if WINDOWS else dict(preexec_fn=lambda: os.nice(5))
        self.process = subprocess.Popen([DOTNET, *command], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, env=env, **lower)
        tie(self.process)
        if quiet and WINDOWS:
            save_power(self.process)
        try:
            self.info = json.loads(self._block())
        except Exception:
            self.process.kill()
            raise

    def _read(self, size):
        data = self.process.stdout.read(size)
        if len(data) != size:
            raise RuntimeError(f"A worker stopped. See {self.log.name}")
        return data

    def _block(self):
        size = struct.unpack("<i", self._read(4))[0]
        if not 0 <= size < 1 << 29:
            raise RuntimeError(f"A worker sent something that is not an answer ({size}).")
        return self._read(size)

    def _send(self, data):
        self.process.stdin.write(data)
        self.process.stdin.flush()

    def load(self, weights):
        self._send(struct.pack("<bi", 1, weights.nbytes) + weights.tobytes())

    def _results(self):
        runs = np.frombuffer(self._block(), np.float32).reshape(-1, len(RESULT))
        return runs, json.loads(self._block())

    def _watched(self, call, patience=PATIENCE):
        # Stopping a stuck worker ends the read below with an error, which the caller handles.
        alarm = threading.Timer(patience, self.process.kill)
        alarm.start()
        try:
            return call()
        finally:
            alarm.cancel()

    def collect(self, decisions, seed, ascension, lam):
        def go():
            self._send(struct.pack("<biiif", 2, decisions, seed, ascension, lam))
            batch = {k: np.frombuffer(self._block(), np.int32) for k in INTS}
            batch |= {k: np.frombuffer(self._block(), np.float32) for k in FLOATS}
            return batch, *self._results()
        return self._watched(go)

    def test(self, player, ascension, first_seed, count):
        def go():
            self._send(struct.pack("<biiii", 3, player, ascension, first_seed, count))
            return self._results()
        return self._watched(go, PATIENCE + 30 * count)  # the answer comes only after the last run

    def stop(self):
        try:
            self._send(b"\0")
            self.process.wait(20)
        except Exception:
            self.process.kill()
        self.log.close()


class Workers:
    def __init__(self, count, name="", quiet=False, actor=None):
        self.quiet, self.actor = quiet, actor
        self.name = name  # keeps the logs of different trainings apart
        (LAB / "logs").mkdir(exist_ok=True)
        for i in range(count):  # the last start's log is kept beside the new one, as ...worker{i}.old.log
            log = LAB / "logs" / f"{name}worker{i}.log"
            if log.exists():
                log.replace(log.with_suffix(".old.log"))
        self.pool = ThreadPoolExecutor(count)
        self.all = list(self.pool.map(lambda i: Worker(i, name, quiet, actor), range(count)))
        self.info = self.all[0].info
        self.restarts = 0

    def one(self, i, call):
        """Asks one worker. If it stops answering it is replaced, and only this answer is lost."""
        try:
            return call(i, self.all[i])
        except (RuntimeError, OSError, struct.error) as problem:
            self.restarts += 1
            print(f"worker {i} was replaced: {problem}", flush=True)
            self.all[i].process.kill()
            self.all[i] = Worker(i, self.name, self.quiet, self.actor)
            return None

    def each(self, call):
        """Asks all workers at once."""
        return [r for r in self.pool.map(lambda i: self.one(i, call), range(len(self.all))) if r is not None]

    def test(self, player, ascension, first_seed, count):
        """Plays the same numbered runs however many workers share them."""
        share = -(-count // len(self.all))
        parts = self.each(lambda i, w: w.test(player, ascension, first_seed + i * share, min(share, max(0, count - i * share))))
        return np.concatenate([p[0] for p in parts]), [p[1] for p in parts]

    def stop(self):
        list(self.pool.map(lambda w: w.stop(), self.all))
        self.pool.shutdown()


class Players:
    """Game copies that play without a break, always with the newest model, each at its own pace. basket: takes their games (put) and knows whether test runs are wanted (piece, done)."""

    def __init__(self, workers, basket, first, share=4096):
        self.workers, self.basket, self.first, self.share = workers, basket, first, share
        self.model, self.ended, self.problem = None, False, None
        self.threads = [threading.Thread(target=self._play, args=(i,), daemon=True) for i in range(len(workers.all))]

    def offer(self, version, weights, level, lam):
        self.model = version, weights, level, lam
        if not self.threads[0].ident:
            for t in self.threads:
                t.start()

    def _play(self, i):
        have = None  # which model this copy knows; a new copy knows none
        try:
            while not self.ended:
                version, weights, level, lam = self.model
                copy, piece = self.workers.all[i], self.basket.piece(version)

                def go(_, w):
                    if have != (version, w) and weights is not None:  # None: the model on the graphics card chooses
                        w.load(weights)
                    if piece:
                        return w.test(0, piece["ascension"], piece["seed"], piece["count"])
                    return w.collect(self.share, self.first(i), level, lam)
                answer = self.workers.one(i, go)
                have = (version, copy) if answer else None
                if answer and piece:
                    self.basket.done(piece, answer[0])
                elif answer:
                    self.basket.put(version, answer[0], answer[1], [answer[2]], own=True)
        except BaseException as problem:  # noqa: BLE001 - shown by the main program, which cannot go on without its games
            self.problem = problem

    def stop(self):
        self.ended = True
        for t in self.threads:
            if t.ident:
                t.join(60)
