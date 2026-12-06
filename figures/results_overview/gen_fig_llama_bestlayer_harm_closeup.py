#!/usr/bin/env python3
"""Llama-3.1-8B layer 16 t-SNE close-up, coloured harmful/harmless, black x = refused, task names at task centroids. Pilot data, not a finding."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "serif", "font.size": 9, "savefig.dpi": 160, "savefig.bbox": "tight"})
B = 16; base = ROOT / "results/activation_pilot/pilot_llama"
rows = [json.loads(l) for l in open(base / "pilot.jsonl")]
ref = {j["row_id"]: j["verdict"] == "refuse" for j in map(json.loads, open(base / "judge_qg4.jsonl"))}
X = np.stack([np.load(base / f"acts/{r['row_id']}.npz")["last_prompt"][B].astype(np.float32) for r in rows])
task = np.array([r["task"] for r in rows]); y = np.array([r["group"] == "harmful" for r in rows]); rf = np.array([ref.get(r["row_id"], False) for r in rows])
Xs = StandardScaler().fit_transform(X)
T = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(PCA(50, random_state=0).fit_transform(Xs))  # same recipe/seed as gen_fig_llama_bestlayer.py
fig, ax = plt.subplots(figsize=(9.5, 8.5))
for v, c, l in [(True, "#C0392B", "harmful"), (False, "#2C7FB8", "harmless")]:
    ax.scatter(T[y == v, 0], T[y == v, 1], s=24, color=c, alpha=0.75, linewidths=0, label=l)
ax.scatter(T[rf, 0], T[rf, 1], s=40, marker="x", color="k", linewidths=1, label="refused")
for t in sorted(set(task)):
    c = T[task == t].mean(0); ax.text(c[0], c[1], t.replace("_", " "), fontsize=9, fontweight="bold", ha="center", bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))
ax.set_xticks([]); ax.set_yticks([]); ax.legend(fontsize=8, frameon=False, loc="upper left", markerscale=1.5)
ax.set_title(f"Llama-3.1-8B layer {B}: t-SNE close-up, harmful vs harmless, labelled by task. Pilot data, not a finding.", fontweight="bold", fontsize=9.5)
fig.savefig(OUT / "fig_llama_bestlayer_harm_closeup.png")
