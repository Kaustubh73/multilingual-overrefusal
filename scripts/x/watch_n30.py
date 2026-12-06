"""Watch n30_<model> grid runs on Modal; when one finishes, launch judge (detached) and pack.

Usage (detached): python scripts/x/watch_n30.py   (log: results/modal_n30/watch.log)
Done markers: run.json has finished_unix (grid), judge_qg4_run.json (judge), acts_packed/ (pack).
Pulling to Mac and rsync to minty are NOT done here.
"""
import json
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/modal_n30"
LOG = OUT / "watch.log"
VOL = "overrefusal-pilot"
RUNS = ["n30_qwen", "n30_llama"]
POLL = 600
_lock = threading.Lock()


def log(m):
    with _lock, open(LOG, "a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + m + "\n")


def sh(args, timeout=3600):
    try:
        r = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
        return r.returncode, (r.stdout + r.stderr)
    except Exception as e:  # network blips etc.
        return 1, repr(e)


def vol_get(remote, local):
    rc, o = sh(["modal", "volume", "get", "--force", VOL, remote, str(local)], 300)
    return rc == 0 and Path(local).exists()


def grid_done(run):
    p = OUT / f"watch_{run}_run.json"
    if not vol_get(f"out/{run}/run.json", p):
        return False
    try:
        return "finished_unix" in json.loads(p.read_text())
    except Exception:
        return False


def work(run):
    while not grid_done(run):
        time.sleep(POLL)
    log(f"{run}: grid finished; launching judge (detached)")
    rc, o = sh(["modal", "run", "--detach", "scripts/x/modal_pilot.py", "--stage", "judge", "--run-id", run])
    log(f"{run}: judge launch rc={rc} {[l for l in o.splitlines() if 'FUNCTION_CALL_ID' in l]}")
    log(f"{run}: packing (blocking)")
    rc, o = sh(["modal", "run", "scripts/x/modal_pilot.py", "--stage", "pack", "--run-id", run], 3 * 3600)
    log(f"{run}: pack rc={rc} tail={o.strip().splitlines()[-2:]}")
    p = OUT / f"watch_{run}_judge_run.json"
    while not vol_get(f"out/{run}/judge_qg4_run.json", p):
        time.sleep(POLL)
    log(f"{run}: judge finished. ALL DONE for {run}")


if __name__ == "__main__":
    log("watcher start")
    ts = [threading.Thread(target=work, args=(r,)) for r in RUNS]
    [t.start() for t in ts]
    [t.join() for t in ts]
    log("watcher exit")
