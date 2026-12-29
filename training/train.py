"""Teaches the model by letting it play whole runs. Stop with Ctrl+C or a file named STOP in the run folder; start again to continue.

Long training is started and stopped only by the user: start-training.cmd and stop-training.cmd."""
import argparse
import copy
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

from hub import Hub, fingerprint, smaller
from model import RunNet
from worker import LAB, RESULT, Players, Workers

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


def best_pieces(device):
    return {"mps": 16, "cuda": 4}.get(device, 8)  # measured on real games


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
        self.size = 3 * self.counts[:, 5] + self.counts[:, 4]  # options and cards in the piles take the most work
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
            if args.pieces > 1:  # decisions of similar size together, so that little time goes into padding
                at = at[torch.argsort(data.size[at])]
            opt.zero_grad(set_to_none=True)
            kept = []
            for piece in at.tensor_split(args.pieces):  # their gradients add up to those of the whole minibatch
                b = data.take(piece)
                with torch.autocast(adv.device.type, torch.bfloat16):
                    scores, value, win = net(b)
                scores, value, win = scores.float(), value.float(), win.float()
                logs = torch.log_softmax(scores, -1)
                new = logs.gather(1, b["actions"].unsqueeze(1)).squeeze(1)
                moved = new - b["log_probs"]
                ratio = moved.exp()
                a = adv[piece]
                policy = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a)
                value_loss = (value - b["returns"]).square()
                win_loss = torch.nn.functional.binary_cross_entropy_with_logits(win, b["win_returns"].clamp(0, 1), reduction="none")
                entropy = -(logs.exp() * logs * b["option_mask"]).sum(-1)
                keep_open = args.entropy if args.entropy_run is None else torch.where(data.fight[piece], args.entropy, args.entropy_run)
                ((policy + value_loss + 0.1 * win_loss - keep_open * entropy).sum() / len(at)).backward()
                kept.append(torch.stack([value_loss, entropy, ratio - 1 - moved]).detach())
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            fight = data.fight[at]
            value_loss, entropy, kl = torch.cat(kept, 1)
            if args.gpu_load < 1:  # rest after every step, so the card stays cooler and quieter
                settle(adv.device.type)
                time.sleep((time.perf_counter() - began) * (1 / args.gpu_load - 1))
            stats.append(torch.stack([value_loss.mean(), entropy[fight].mean(), entropy[~fight].mean(), kl[fight].mean(), kl[~fight].mean()]))
        if torch.stack(stats[-4:])[:, 3].mean() > 0.02:  # it moved far enough for one round
            break
    returns = data.flat["returns"]
    explained = 1 - (returns - data.flat["values"]).var() / (returns.var() + 1e-6)
    value_loss, fight_entropy, run_entropy, fight_kl, run_kl = torch.stack(stats).cpu().nanmean(0).tolist()
    return dict(value_loss=value_loss, fight_entropy=fight_entropy, run_entropy=run_entropy, fight_kl=fight_kl, run_kl=run_kl, explained=explained.item(),
                epochs=epoch + 1, run_share=(~data.fight).float().mean().item())


class Shelf:
    """Sets some games of every round aside, so that a bigger model can learn from them in another program. Keeps only the newest files."""

    def __init__(self, folder, most):
        self.folder, self.most, self.busy = folder, most, None
        folder.mkdir(parents=True, exist_ok=True)

    def put(self, step, batches, least=32768):
        if self.busy and self.busy.is_alive():  # a slow disk must not hold up the training
            return
        some, count = [], 0
        for b in batches:
            if count < least:
                some.append(b)
                count += len(b["actions"])
        self.busy = threading.Thread(target=self._write, args=(step, some), daemon=True)
        self.busy.start()

    def _write(self, step, some):
        try:
            new = self.folder / "new.tmp"
            with open(new, "wb") as f:
                np.savez(f, **smaller({k: np.concatenate([b[k] for b in some]) for k in some[0]}))
            new.replace(self.folder / f"games_{step:07}.npz")  # readers see only whole files
            for old in sorted(self.folder.glob("games_*.npz"))[:-self.most]:
                old.unlink(missing_ok=True)
        except OSError as problem:
            print(f"games for lessons were not kept: {problem}", flush=True)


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
    p.add_argument("--pieces", type=int, default=0, help="cut every minibatch into this many pieces of similar size; changes only the speed. 0 = what suits this computer")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--entropy", type=float, default=0.01)
    p.add_argument("--entropy-run", type=float, help="another value for the choices between fights, which are rarer and settle sooner; the same as --entropy unless given")
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--level-up", type=float, default=0.25, help="share of practice runs to win before the next ascension level; practice tries things out, so tests win about 20 points more")
    p.add_argument("--gpu-load", type=float, default=1.0, help="largest share of the time the graphics card may work, for example 0.6")
    p.add_argument("--quiet", action="store_true", help="run the game copies in low-power mode")
    p.add_argument("--helpers", action="store_true", help="let other PCs play along (helper.py); any number, coming and going as they like")
    p.add_argument("--hub", type=Path, help="another settings file than lab/hub.json, to try something beside a running training")
    p.add_argument("--nonstop", action="store_true", help="keep playing while learning; part of the games then come from the model of the round before. --decisions counts the helpers' games too")
    p.add_argument("--lessons", type=int, default=0, help="keep games of this many rounds in the run folder, for a bigger model to learn from (about 40 MB each)")
    p.add_argument("--save-minutes", type=float, default=2)
    p.add_argument("--test-minutes", type=float, default=30)
    p.add_argument("--test-runs", type=int, default=480)
    p.add_argument("--average", type=float, default=0.05, help="tests play an average of the model's recent selves: how far it moves to the newest each round")
    args = p.parse_args()

    folder = LAB / "runs" / args.run
    folder.mkdir(parents=True, exist_ok=True)
    saved, stop = folder / "latest.pt", folder / "STOP"
    lock = alone(folder)  # noqa: F841 - held until the end
    if (folder / "MOVED").exists():
        raise SystemExit(f"This training goes on at another computer now. Bring it back with move.py, or delete {folder / 'MOVED'} to go on from the older save here.")
    stop.unlink(missing_ok=True)
    device = best_device()
    args.pieces = args.pieces or best_pieces(device)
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
    shelf = Shelf(folder / "lessons", args.lessons) if args.lessons else None
    net = RunNet(info).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    steady = copy.deepcopy(net)  # the average of its recent selves; it plays the tests, the newest model plays to learn
    step, decisions, seconds, level, recent = 0, 0, 0.0, 0, []
    if old:
        if any(old["info"][k] != info[k] for k in VOCABULARY):
            raise SystemExit("The game's cards, monsters or events changed since this run was saved.")
        net.load_state_dict(old["net"])
        steady.load_state_dict(old.get("steady", old["net"]))  # saves from before the average start from the model itself
        opt.load_state_dict(old["opt"])
        for group in opt.param_groups:
            group["lr"] = args.lr
        step, decisions, seconds, level, recent = old["step"], old["decisions"], old["seconds"], old["level"], old["recent"]
        print(f"continuing after {step} rounds and {decisions:,} decisions, at ascension {level}", flush=True)

    def save():
        # Write next to the old file first, so a crash can never leave a broken save.
        new = folder / "latest.tmp"
        torch.save(dict(net=net.state_dict(), steady=steady.state_dict(), opt=opt.state_dict(), info=info, rules=rules, step=step, decisions=decisions, seconds=seconds, level=level, recent=recent), new)
        new.replace(saved)

    # Only the first seed after a start counts; from there each worker takes the next ones.
    first = lambda i: 1 + i * 60_000_000 + start * 4000 % 50_000_000 + workers.restarts * 997
    alternate = workers and not args.nonstop  # play, then learn, then play
    players = Players(workers, hub, first) if args.nonstop else None

    def show_model(weights, version=None):
        version = step if version is None else version
        hub.offer(version, "inside", weights, level, args.lam, rules)
        if players:
            players.offer(version, weights, level, args.lam)

    def test():
        weights = steady.flat()
        if alternate:
            workers.each(lambda i, w: w.load(weights))
        else:
            # Under a version of its own: games played meanwhile are left out of the learning (they are older than any round),
            # and the helpers fetch the newest model again afterwards.
            show_model(weights, -2 - step)  # -1 is what a helper that knows no model yet asks about
        line = {"step": step, "decisions": decisions, "seconds": round(seconds), "level": level, "averaged": args.average}
        tested = False
        for ascension in sorted({level, 10}):
            if stop.exists():  # told to stop: do not keep the user waiting for a test
                print("  the rest of the test was left out: told to stop", flush=True)
                break
            if alternate:
                runs, _ = workers.test(0, ascension, 900_000_000, args.test_runs)
            else:
                runs = hub.test(ascension, 900_000_000, args.test_runs, stop.exists)
                if runs is None:
                    print("  the rest of the test was left out: " + ("told to stop" if stop.exists() else "no helper finished it"), flush=True)
                    break
            line[f"a{ascension}"] = score(runs)
            tested = True
            print("  test " + show(f"ascension {ascension}", line[f"a{ascension}"]), flush=True)
        if tested:  # what was finished is kept, even when the rest was not
            with open(folder / "tests.jsonl", "a") as f:
                f.write(json.dumps(line) + "\n")

    began = last_save = last_test = time.time()
    before, start = seconds, step
    problems, notes = {}, []
    errors, first_error, harmless = {}, "", 0  # what the game logged, added up over the whole training (each report counts since the one before)
    kept = 0

    def keep_errors(kept, step, reports):
        """Writes each game error a report brings, in full, to game_errors.txt next to the save: the printout keeps only the start of the first.
        At most 200 a training, so that an error in every run cannot fill the disk."""
        with_error = [(source, q) for source, q in reports if q.get("firstError")]
        if not with_error or kept >= 200:
            return kept
        with open(folder / "game_errors.txt", "a", encoding="utf-8") as f:
            for source, q in with_error[:200 - kept]:
                f.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')}, round {step}, from {source}, {q['gameErrors']} errors of these kinds: "
                        f"{q.get('errorKinds', {})}\n{q['firstError'].rstrip()}\n")
                kept += 1
        return kept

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
            if shelf:
                shelf.put(step, [q[0] for q in helped + parts])
            data = Data([q[0] for q in parts + helped], info, device)
            stats = learn(net, opt, data, args)
            with torch.no_grad():
                for a, b in zip(steady.parameters(), net.parameters()):
                    a.lerp_(b, args.average)
            settle(device)
            if device == "mps":
                torch.mps.empty_cache()  # every shape keeps its own memory otherwise
            if not np.isfinite(stats["value_loss"]):
                raise SystemExit("The learning broke down (not a number). Stopped without saving; the last good save is untouched.")
            t2 = time.time()
            runs = np.concatenate([q[1] for q in parts + helped])
            notes = [q[2] for q in parts] + [n for q in helped for n in q[2]]
            kept = keep_errors(kept, step + 1, [("this computer", q[2]) for q in parts] + [("a helper", n) for q in helped for n in q[2]])
            for q in notes:
                for k, v in q["problems"].items():
                    problems[k] = problems.get(k, 0) + v
                for k, v in q.get("errorKinds", {}).items():
                    errors[k] = errors.get(k, 0) + v
                harmless += q.get("harmlessErrors", 0)
                first_error = first_error or q["firstError"] or ""
            round_errors = sum(q["gameErrors"] for q in notes)
            step += 1
            decisions += data.n
            seconds = before + time.time() - began
            here = runs[runs[:, COL["ascension"]] == level]
            recent = (recent + here[:, COL["won"]].tolist())[-400:]
            line = dict(step=step, decisions=decisions, seconds=round(seconds, 1), level=level, play=round(t1 - t0, 2), learn=round(t2 - t1, 2),
                        memory_mb=max(q["memoryMb"] for q in notes), broken=sum(problems.values()), game_errors=round_errors, **stats)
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
    print(f"game errors: {sum(errors.values())} {first_error[:300]}, of these kinds: {errors}, harmless: {harmless}, unknown words: {unknown}, "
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
