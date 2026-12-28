"""One look at a running training: is it alive, healthy and improving? Only reads. Usage: health.py [run]"""
import json
import subprocess
import sys
import time
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent / "lab"
run = sys.argv[1] if len(sys.argv) > 1 else "regent"
folder = LAB / "runs" / run
lines = [json.loads(x) for x in open(folder / "log.jsonl")]
last, warn = lines[-1], []
age = time.time() - (folder / "log.jsonl").stat().st_mtime
saved = (time.time() - (folder / "latest.pt").stat().st_mtime) / 60 if (folder / "latest.pt").exists() else None
mean = lambda part, key: sum(x.get(key) or 0 for x in part) / max(1, len(part))
hour = [x for x in lines if x["seconds"] > last["seconds"] - 3600]
before = [x for x in lines if last["seconds"] - 7200 < x["seconds"] <= last["seconds"] - 3600]
span = max(1, hour[-1]["seconds"] - hour[0]["seconds"])
speed = (hour[-1]["decisions"] - hour[0]["decisions"]) / span

print(f"{time.strftime('%H:%M')}  trained {last['seconds'] / 3600:.1f} h, {last['decisions'] / 1e6:.0f} million decisions, {speed:,.0f} per second, last round {age:.0f} s ago, saved {saved and round(saved, 1)} min ago")
for name, part in (("last hour", hour), ("hour before", before)):
    if part:
        print(f"{name:<12} level {part[-1]['level']}  won {mean(part, 'win'):.1%}  past act 1 {mean(part, 'act1'):.1%}  past act 2 {mean(part, 'act2'):.1%}  floor {mean(part, 'floor'):.1f}  explained {mean(part, 'explained'):.2f}  "
              f"entropy {mean(part, 'fight_entropy'):.2f}/{mean(part, 'run_entropy'):.2f}  kl {mean(part, 'fight_kl'):.4f}/{mean(part, 'run_kl'):.4f}  value loss {mean(part, 'value_loss'):.4f}")
levels = {}
for x in lines:
    levels.setdefault(x["level"], x["seconds"] / 3600)
print("levels reached at hour:", {k: round(v, 1) for k, v in levels.items()})
if (folder / "tests.jsonl").exists():
    for x in [json.loads(t) for t in open(folder / "tests.jsonl")][-3:]:
        print(f"test at {x['decisions'] / 1e6:.0f} M: " + "; ".join(f"A{k[1:]} won {v['win']:.1%}, act 1 {v['act1']:.1%}, act 2 {v['act2']:.1%}, floor {v['floor']:.1f}, {v['runs']} runs" for k, v in x.items() if isinstance(v, dict)))
try:
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,fan.speed,power.draw,memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
except OSError:
    gpu = "not shown on this computer"
print(f"graphics card (temperature, fan, power, memory): {gpu};  largest game copy {last['memory_mb']} MB;  broken runs {last['broken']}")
problems = {}
for f in (LAB / "logs").glob(f"{run}-worker*.log"):
    for x in open(f, encoding="utf-8", errors="replace"):
        if "Exception: " in x and not x.startswith((" ", "System.")):
            problems[x.strip()[:160]] = problems.get(x.strip()[:160], 0) + 1
if age > 400:
    warn.append("no new round for a while: stopped or stuck")
if saved is None or saved > 15:
    warn.append("the last save is old")
if min(x["memory_mb"] for x in lines[-10:]) > 1000:  # it goes up and down; only a lasting rise is a problem
    warn.append("a game copy is using a lot of memory")
if last["broken"] > 0.001 * sum(x.get("runs", 0) for x in lines):
    warn.append("more than 1 run in 1,000 breaks")
if before and speed < 0.7 * (before[-1]["decisions"] - before[0]["decisions"]) / max(1, before[-1]["seconds"] - before[0]["seconds"]):
    warn.append("much slower than the hour before")
if mean(lines[-20:], "explained") < 0.3 and last["seconds"] > 1800:
    warn.append("the model predicts results badly")
if before and hour[-1]["level"] == before[-1]["level"] and mean(hour, "floor") < 0.85 * mean(before, "floor"):
    warn.append("play got clearly worse")
if problems:
    print("reasons in the logs:", problems)
print("WARNINGS: " + "; ".join(warn) if warn else "all good")