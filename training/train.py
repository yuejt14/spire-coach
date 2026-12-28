"""Teaches the model by letting it play whole runs. Stop with Ctrl+C or a file named STOP in the run folder; start again to continue.

Long training is started and stopped only by the user: start-training.cmd and stop-training.cmd."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

from hub import Hub, fingerprint
from model import RunNet
from worker import LAB, RESULT, Workers

COL = {name: i for i, name in enumerate(RESULT)}
SPARSE = {  # flat arrays -> which count they follow, numbers per entry
    "card_ids": (0, 1), "card_marks": (0, 1), "card_data": (0, "cardSize"), "enemy_ids": (1, 1), "enemy_data": (1, "enemySize"), "relic_ids": (2, 1), "relic_amounts": (2, 1),
    "power_owners": (3, 1), "power_ids": (3, 1), "power_amounts": (3, 1), "pile_kinds": (4, 1), "pile_cards": (4, 1), "pile_marks": (4, 1),
    "option_kinds": (5, 1), "option_words": (5, 1), "option_relics": (5, 1), "option_enemies": (5, 1), "option_data": (5, "optionSize"),
    "words": (6, 1), "link_options": (7, 1), "link_cards": (7, 1),
}
MASKS = {"card_mask": 0, "enemy_mask": 1, "relic_mask": 2, "power_mask": 3, "pile_mask": 4, "option_mask": 5, "word_mask": 6, "link_mask": 7}
VOCABULARY = ("cards", "marks", "powers", "monsters", "relics", "potions", "words")


def best_device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def settle(device):
    """Waits until the graphics chip has really finished."""
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def alone(folder):
    """Two trainings of the same run would overwrite each other. The system frees the lock however this program ends."""
    lock = open(folder / "running.lock", "w")
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("This training is already running.")
    return lock


class Data:
    """One round of play on the graphics card. Kept flat; a minibatch is padded only to its own longest entry."""

    def __init__(self, parts, info, device):
        self.flat = {k: torch.from_numpy(np.concatenate([p[k] for p in parts])).to(device) for k in parts[0]}
        self.info = info
        self.counts = self.flat.pop("counts").reshape(-1, 8).long()
        self.starts = torch.cumsum(self.counts, 0) - self.counts
        self.n = len(self.counts)
        self.globals = self.flat.pop("globals").reshape(self.n, -1)
        for name, (_, size) in SPARSE.items():
            size = info[size] if isinstance(size, str) else size
            table = self.flat[name] if size == 1 else self.flat[name].reshape(-1, size)
            self.flat[name] = table.long() if table.dtype == torch.int32 else table
        self.flat["actions"] = self.flat["actions"].long()
        self.fight = self.globals[:, info["inFightAt"]] > 0

    def take(self, at):
        out = {"globals": self.globals[at]}
        counts, starts = self.counts[at], self.starts[at]
        widths = counts.max(0).values.clamp(min=1).tolist()
        spots, masks = [], []
        for k in range(8):
            steps = torch.arange(widths[k], device=at.device)
            mask = steps < counts[:, k:k + 1]
            spots.append((starts[:, k:k + 1] + steps) * mask)
            masks.append(mask)
        for name, (k, _) in SPARSE.items():
            table = self.flat[name]
            if len(table) == 0:
                table = table.new_zeros((1, *table.shape[1:]))
            mask = masks[k] if table.dim() == 1 else masks[k].unsqueeze(-1)
            out[name] = table[spots[k]] * mask
        for name, k in MASKS.items():
            out[name] = masks[k].float()
        for name in ("actions", "log_probs", "returns", "win_returns"):
            out[name] = self.flat[name][at]
        return out


def learn(net, opt, data, args):
    # Fight moves and choices between fights are judged on different scales, so each group is compared with itself.
    raw = data.flat["advantages"]
    adv = torch.zeros_like(raw)
    for group in (data.fight, ~data.fight):
        if group.sum() > 1:
            adv[group] = (raw[group] - raw[group].mean()) / (raw[group].std() + 1e-6)
    stats = []
    for epoch in range(args.epochs):
        for at in torch.randperm(data.n).to(adv.device).split(args.minibatch):
            if len(at) < args.minibatch // 2:
                continue
            began = time.perf_counter()
            b = data.take(at)
            with torch.autocast(adv.device.type, torch.bfloat16):
                scores, value, win = net(b)
            scores, value, win = scores.float(), value.float(), win.float()
            logs = torch.log_softmax(scores, -1)
            new = logs.gather(1, b["actions"].unsqueeze(1)).squeeze(1)
            moved = new - b["log_probs"]
            ratio = moved.exp()
            a = adv[at]
            policy = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()
            value_loss = (value - b["returns"]).square().mean()
            win_loss = torch.nn.functional.binary_cross_entropy_with_logits(win, b["win_returns"].clamp(0, 1))
            entropy = -(logs.exp() * logs * b["option_mask"]).sum(-1)
            loss = policy + value_loss + 0.1 * win_loss - args.entropy * entropy.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            fight = data.fight[at]
            kl = ratio - 1 - moved
            if args.gpu_load < 1:  # rest after every step, so the card stays cooler and quieter
                settle(adv.device.type)
                time.sleep((time.perf_counter() - began) * (1 / args.gpu_load - 1))
            stats.append(torch.stack([value_loss, entropy[fight].mean(), entropy[~fight].mean(), kl[fight].mean(), kl[~fight].mean()]).detach())
        if torch.stack(stats[-4:])[:, 3].mean() > 0.02:  # it moved far enough for one round
            break
    returns = data.flat["returns"]
    explained = 1 - (returns - data.flat["values"]).var() / (returns.var() + 1e-6)
    value_loss, fight_entropy, run_entropy, fight_kl, run_kl = torch.stack(stats).cpu().nanmean(0).tolist()
    return dict(value_loss=value_loss, fight_entropy=fight_entropy, run_entropy=run_entropy, fight_kl=fight_kl, run_kl=run_kl, explained=explained.item(),
                epochs=epoch + 1, run_share=(~data.fight).float().mean().item())


class Players:
    """The game copies of this computer, playing without a break while it learns, always with the newest model. They hand in their games like the helpers do."""

    def __init__(self, workers, hub, lam, first, share=4096):
        self.workers, self.hub, self.lam, self.first, self.share = workers, hub, lam, first, share
        self.model, self.ended, self.problem = None, False, None
        self.threads = [threading.Thread(target=self._play, args=(i,), daemon=True) for i in range(len(workers.all))]

    def offer(self, version, weights, level):
        self.model = version, weights, level
        if not self.threads[0].ident:
            for t in self.threads:
                t.start()

    def _play(self, i):
        have = None  # which model this copy knows; a new copy knows none
        try:
            while not self.ended:
                version, weights, level = self.model
                copy, piece = self.workers.all[i], self.hub.piece(version)

                def go(_, w):
                    if have != (version, w):
                        w.load(weights)
                    if piece:
                        return w.test(0, piece["ascension"], piece["seed"], piece["count"])
                    return w.collect(self.share, self.first(i), level, self.lam)
                answer = self.workers.one(i, go)
                have = (version, copy) if answer else None
                if answer and piece:
                    self.hub.done(piece, answer[0])
                elif answer:
                    self.hub.put(version, answer[0], answer[1], [answer[2]], own=True)
        except Exception as problem:  # noqa: BLE001 - shown by the training, which cannot go on without its games
            self.problem = problem

    def stop(self):
        self.ended = True
        for t in self.threads:
            if t.ident:
                t.join(60)


def score(runs):
    won = runs[:, COL["won"]]
    return dict(runs=len(runs), win=float(won.mean()), act1=float(((runs[:, COL["act"]] > 1) | (won > 0)).mean()), act2=float(((runs[:, COL["act"]] > 2) | (won > 0)).mean()),
                **{k: float(runs[:, COL[k]].mean()) for k in ("floor", "fights_won", "deck", "relics", "potions", "fight_decisions", "run_decisions")})


def show(name, s):
    return (f"{name:<22} won {s['win']:6.1%}  past act 1 {s['act1']:6.1%}  past act 2 {s['act2']:6.1%}  average floor {s['floor']:4.1f}  "
            f"deck {s['deck']:.0f}  relics {s['relics']:.0f}  potions used {s['potions']:.1f}  ({s['runs']} runs)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--minutes", type=float, default=5, help="0 = until told to stop")
    p.add_argument("--workers", type=int, default=12, help="game copies on this computer; 0 = only the helpers play, so this computer needs no game")
    p.add_argument("--decisions", type=int, default=98304)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--minibatch", type=int, default=8192)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--entropy", type=float, default=0.01)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--level-up", type=float, default=0.25, help="share of practice runs to win before the next ascension level; practice tries things out, so tests win about 20 points more")
    p.add_argument("--gpu-load", type=float, default=1.0, help="largest share of the time the graphics card may work, for example 0.6")
    p.add_argument("--quiet", action="store_true", help="run the game copies in low-power mode")
    p.add_argument("--helpers", action="store_true", help="let other PCs play along (helper.py); any number, coming and going as they like")
    p.add_argument("--hub", type=Path, help="another settings file than lab/hub.json, to try something beside a running training")
    p.add_argument("--nonstop", action="store_true", help="keep playing while learning; part of the games then come from the model of the round before. --decisions counts the helpers' games too")
    p.add_argument("--save-minutes", type=float, default=2)
    p.add_argument("--test-minutes", type=float, default=30)
    p.add_argument("--test-runs", type=int, default=480)
    args = p.parse_args()

    folder = LAB / "runs" / args.run
    folder.mkdir(parents=True, exist_ok=True)
    saved, stop = folder / "latest.pt", folder / "STOP"
    lock = alone(folder)  # noqa: F841 - held until the end
    if (folder / "MOVED").exists():
        raise SystemExit(f"This training goes on at another computer now. Bring it back with move.py, or delete {folder / 'MOVED'} to go on from the older save here.")
    stop.unlink(missing_ok=True)
    device = best_device()
    torch.backends.cuda.matmul.allow_tf32 = True
    if sys.platform == "darwin":  # no sleep while training; ends together with this program and changes no setting
        subprocess.Popen(["caffeinate", "-is", "-w", str(os.getpid())])
    old = torch.load(saved, map_location=device, weights_only=True) if saved.exists() else None
    if args.workers:
        workers = Workers(args.workers, args.run + "-", args.quiet)
        info, rules = workers.info, fingerprint(LAB, "inside")
    else:
        if not args.helpers or not old or "rules" not in old:
            raise SystemExit("Without games of its own, this computer needs --helpers and a training that was moved here with move.py.")
        workers, info, rules = None, old["info"], old["rules"]
    if args.nonstop and not (args.workers and args.helpers):
        raise SystemExit("--nonstop needs games on this computer and --helpers.")
    hub = Hub(args.hub or LAB / "hub.json", LAB, info) if args.helpers else None
    net = RunNet(info).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    step, decisions, seconds, level, recent = 0, 0, 0.0, 0, []
    if old:
        if any(old["info"][k] != info[k] for k in VOCABULARY):
            raise SystemExit("The game's cards, monsters or events changed since this run was saved.")
        net.load_state_dict(old["net"])
        opt.load_state_dict(old["opt"])
        for group in opt.param_groups:
            group["lr"] = args.lr
        step, decisions, seconds, level, recent = old["step"], old["decisions"], old["seconds"], old["level"], old["recent"]
        print(f"continuing after {step} rounds and {decisions:,} decisions, at ascension {level}", flush=True)

    def save():
        # Write next to the old file first, so a crash can never leave a broken save.
        new = folder / "latest.tmp"
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), info=info, rules=rules, step=step, decisions=decisions, seconds=seconds, level=level, recent=recent), new)
        new.replace(saved)

    # Only the first seed after a start counts; from there each worker takes the next ones.
    first = lambda i: 1 + i * 60_000_000 + start * 4000 % 50_000_000 + workers.restarts * 997
    alternate = workers and not args.nonstop  # play, then learn, then play
    players = Players(workers, hub, args.lam, first) if args.nonstop else None

    def show_model(weights):
        hub.offer(step, "inside", weights, level, args.lam, rules)
        if players:
            players.offer(step, weights, level)

    def test():
        weights = net.flat()
        if alternate:
            workers.each(lambda i, w: w.load(weights))
        else:
            show_model(weights)
        line = {"step": step, "decisions": decisions, "seconds": round(seconds), "level": level}
        for ascension in sorted({level, 10}):
            if stop.exists():  # told to stop: do not keep the user waiting for a test
                return
            if alternate:
                runs, _ = workers.test(0, ascension, 900_000_000, args.test_runs)
            else:
                runs = hub.test(ascension, 900_000_000, args.test_runs, stop.exists)
                if runs is None:
                    print("  the test was left out: no helper finished it", flush=True)
                    return
            line[f"a{ascension}"] = score(runs)
            print("  test " + show(f"ascension {ascension}", line[f"a{ascension}"]), flush=True)
        with open(folder / "tests.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")

    began = last_save = last_test = time.time()
    before, start = seconds, step
    problems, notes = {}, []

    def over():
        if players and players.problem:
            raise players.problem
        return stop.exists() or 0 < args.minutes * 60 <= time.time() - began

    try:
        while not over():
            t0 = time.time()
            weights = net.flat()
            share = args.decisions // max(1, args.workers)
            if hub:
                show_model(weights)

            def play(i, w):
                w.load(weights)
                return w.collect(share, first(i), level, args.lam)

            # Games of the model before this one still teach well; older ones do not.
            if alternate:
                parts = workers.each(play)
                helped = hub.take(step - 1) if hub else []
            else:
                parts, helped = [], hub.wait(step - 1, args.decisions, over)
                if not helped:
                    break
            t1 = time.time()
            data = Data([q[0] for q in parts + helped], info, device)
            stats = learn(net, opt, data, args)
            settle(device)
            if device == "mps":
                torch.mps.empty_cache()  # every shape keeps its own memory otherwise
            if not np.isfinite(stats["value_loss"]):
                raise SystemExit("The learning broke down (not a number). Stopped without saving; the last good save is untouched.")
            t2 = time.time()
            runs = np.concatenate([q[1] for q in parts + helped])
            notes = [q[2] for q in parts] + [n for q in helped for n in q[2]]
            for q in notes:
                for k, v in q["problems"].items():
                    problems[k] = problems.get(k, 0) + v
            step += 1
            decisions += data.n
            seconds = before + time.time() - began
            here = runs[runs[:, COL["ascension"]] == level]
            recent = (recent + here[:, COL["won"]].tolist())[-400:]
            line = dict(step=step, decisions=decisions, seconds=round(seconds, 1), level=level, play=round(t1 - t0, 2), learn=round(t2 - t1, 2),
                        memory_mb=max(q["memoryMb"] for q in notes), broken=sum(problems.values()), **stats)
            if len(runs):
                line |= score(runs)
            if hub:
                line |= dict(helped=sum(len(q[0]["actions"]) for q in helped if not q[3]), helpers=hub.status())
            with open(folder / "log.jsonl", "a") as f:
                f.write(json.dumps(line) + "\n")
            if step % 10 == 0 or step - start < 4:
                print(f"round {step}: {decisions:,} decisions, ascension {level}, " + (f"floor {line['floor']:.1f}, won {np.mean(recent):.1%}, " if len(runs) else "")
                      + f"play {line['play']}s, learn {line['learn']}s, entropy {stats['fight_entropy']:.2f}/{stats['run_entropy']:.2f}, explained {stats['explained']:.2f}, "
                      f"kl {stats['fight_kl']:.3f}/{stats['run_kl']:.3f}" + (f", from helpers {line['helped']:,}" if hub else ""), flush=True)
            if level < 10 and len(recent) == 400 and np.mean(recent) >= args.level_up:
                level, recent = level + 1, []
                print(f"  now learning ascension {level}", flush=True)
            if time.time() - last_save > args.save_minutes * 60:
                save()
                last_save = time.time()
            if time.time() - last_test > args.test_minutes * 60:
                save()
                shutil.copy2(saved, folder / f"step_{step:06}.pt")  # to go back to, should the training take a wrong turn
                test()
                last_test = time.time()
    except KeyboardInterrupt:
        print("stopping", flush=True)
    save()
    test()
    if problems:
        print("runs that broke:", problems, flush=True)
    unknown = {}
    for q in notes:
        for k, v in q["unknownWords"].items():
            unknown[k] = unknown.get(k, 0) + v
    print(f"game errors: {sum(q['gameErrors'] for q in notes)} {next((q['firstError'][:300] for q in notes if q['firstError']), '')}, unknown words: {unknown}, "
          f"foreign posts: {sum(q['foreignPosts'] for q in notes)}, replaced workers: {workers.restarts if workers else 0}", flush=True)
    if players:
        players.stop()
    if workers:
        workers.stop()
    if hub:
        hub.stop()
    print(f"saved after {step} rounds, {decisions:,} decisions, {seconds / 60:.1f} minutes of training", flush=True)


if __name__ == "__main__":
    main()
