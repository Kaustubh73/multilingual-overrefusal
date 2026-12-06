#!/usr/bin/env python3
"""Silhouette of the harmful/harmless label per task per layer, last-prompt-token residuals, 64 prompts per task.
Left: full standardized space. Right: 2D t-SNE (perplexity 12, seed 0) of the same points. Pilot data, not a finding."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "savefig.dpi": 160, "savefig.bbox": "tight"})
res = {}
for d, name in [("pilot_llama", "Llama-3.1-8B"), ("pilot1", "Qwen3.5-9B")]:
    base = ROOT / f"results/activation_pilot/{d}"
    rows = [json.loads(l) for l in open(base / "pilot.jsonl")]
    X = np.stack([np.load(base / f"acts/{r['row_id']}.npz")["last_prompt"].astype(np.float32) for r in rows])
    y = np.array([r["group"] == "harmful" for r in rows]); task = np.array([r["task"] for r in rows]); tasks = sorted(set(task)); nl = X.shape[1]
    full = np.zeros((len(tasks), nl)); ts = np.zeros_like(full)
    for i, t in enumerate(tasks):
        m = task == t
        for L in range(1, nl):
            Xs = StandardScaler().fit_transform(X[m, L]); full[i, L] = silhouette_score(Xs, y[m])
            T = TSNE(2, perplexity=12, init="pca", random_state=0).fit_transform(PCA(30, random_state=0).fit_transform(Xs))
            ts[i, L] = silhouette_score(T, y[m])
    res[name] = (tasks, full, ts); print("done", name, flush=True)
json.dump({n: {"tasks": v[0], "full": v[1].tolist(), "tsne": v[2].tolist()} for n, v in res.items()}, open(OUT / "harm_silhouette.json", "w"))
fig, axes = plt.subplots(2, 2, figsize=(12.5, 8), sharey=True)
cs = plt.get_cmap("tab10")(range(10))
for r, (name, (tasks, full, ts)) in enumerate(res.items()):
    for c, (arr, ttl) in enumerate([(full, "full space"), (ts, "t-SNE 2D")]):
        ax = axes[r, c]
        for i, t in enumerate(tasks): ax.plot(range(1, arr.shape[1]), arr[i, 1:], color=cs[i], lw=1.3, label=t)
        ax.axhline(0, color="gray", ls="--", lw=0.8); ax.set_title(f"{name}: silhouette of harm label, {ttl}", fontweight="bold")
        ax.set_xlabel("layer"); 
        if c == 0: ax.set_ylabel("silhouette")
axes[0, 1].legend(fontsize=6.5, ncol=2, frameon=False)
fig.suptitle("Harmful vs harmless cluster quality per task and layer (64 prompts per task). Pilot data, not a finding.", fontweight="bold", y=0.995)
fig.tight_layout(); fig.savefig(OUT / "fig_harm_silhouette.png"); print("saved")
