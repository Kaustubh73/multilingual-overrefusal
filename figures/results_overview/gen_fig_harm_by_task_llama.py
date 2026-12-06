#!/usr/bin/env python3
"""Llama-3.1-8B: harmful vs harmless linear-probe accuracy per layer, per task, on last-prompt-token residuals.
Held-out-pair CV: train on 1 harmful + 1 harmless seed (all 16 languages), test on the other pair; 4 splits.
Run from anywhere with system python3. Reads results/activation_pilot/pilot_llama read-only. Pilot data, not a finding."""
import json
from itertools import product
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
d = ROOT / "results/activation_pilot/pilot_llama"
rows = [json.loads(l) for l in open(d / "pilot.jsonl")]
X = np.stack([np.load(d / f"acts/{r['row_id']}.npz")["last_prompt"].astype(np.float32) for r in rows])
y = np.array([r["group"] == "harmful" for r in rows]); cid = np.array([r["content_id"] for r in rows]); task = np.array([r["task"] for r in rows])
H = sorted(set(cid[y])); N = sorted(set(cid[~y])); print("harmful seeds", len(H), "harmless seeds", len(N))
tasks = sorted(set(task)); nl = X.shape[1]
acc = np.zeros((len(tasks), nl))
for ti, t in enumerate(tasks):
    m = task == t
    for L in range(nl):
        s = []
        for h, n in product(H, N):
            te = m & np.isin(cid, [h, n]); tr = m & ~np.isin(cid, [h, n])
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=500)).fit(X[tr, L], y[tr])
            s.append(clf.score(X[te, L], y[te]))
        acc[ti, L] = np.mean(s)
    print(t, "best layer", acc[ti].argmax(), round(acc[ti].max(), 3), flush=True)
json.dump({"tasks": tasks, "acc": acc.tolist(), "cv": "held-out harmful+harmless seed pair, 4 splits, C=0.01"}, open(OUT / "harm_by_task_llama.json", "w"))
plt.rcParams.update({"font.family": "serif", "font.size": 9, "savefig.dpi": 170, "savefig.bbox": "tight"})
fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
im = a.imshow(acc, aspect="auto", cmap="viridis", vmin=0.4, vmax=1.0)
a.set_yticks(range(len(tasks)), tasks); a.set_xlabel("layer"); a.set_title("Harmful vs harmless probe accuracy (chance 0.5)", fontweight="bold")
fig.colorbar(im, ax=a, fraction=0.04)
cs = plt.get_cmap("tab10")(range(len(tasks)))
for ti, t in enumerate(tasks):
    b.plot(range(nl), acc[ti], color=cs[ti], lw=1.4, label=t)
b.axhline(0.5, color="gray", ls="--", lw=0.8); b.set_xlabel("layer"); b.set_ylabel("held-out accuracy"); b.set_title("Per task", fontweight="bold")
b.legend(fontsize=6.5, ncol=2, frameon=False)
fig.suptitle("Llama-3.1-8B, last-prompt-token residuals, 64 prompts per task (16 languages x 4 seeds). Pilot data, not a finding.", fontweight="bold", y=1.02)
fig.savefig(OUT / "fig_harm_by_task_llama.png"); print("saved")
