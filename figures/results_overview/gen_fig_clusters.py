#!/usr/bin/env python3
"""Cluster views of last-prompt-token residuals (640 prompts) per layer, Qwen3.5-9B and Llama-3.1-8B.
Run from repo root. Reads results/activation_pilot/{pilot1,pilot_llama}/ read-only. Seed fixed."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
LAYERS = [4, 12, 20, 28, 32]
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.titlesize": 9, "savefig.dpi": 170, "savefig.bbox": "tight"})

def load(d):
    rows = [json.loads(l) for l in open(ROOT / f"results/activation_pilot/{d}/pilot.jsonl")]
    X = np.stack([np.load(ROOT / f"results/activation_pilot/{d}/acts/{r['row_id']}.npz")["last_prompt"].astype(np.float32) for r in rows])
    return rows, X  # (n, 33, 4096)

def scat(ax, Z, lab, cmap, legend=False):
    u = sorted(set(lab))
    cs = plt.get_cmap(cmap)(np.linspace(0, 1, max(len(u), 2))) if len(u) > 10 else plt.get_cmap("tab10" if len(u) <= 10 else cmap)(range(len(u)))
    for i, k in enumerate(u):
        m = np.array(lab) == k
        ax.scatter(Z[m, 0], Z[m, 1], s=6, color=cs[i], label=k, alpha=0.8, linewidths=0)
    ax.set_xticks([]); ax.set_yticks([])
    if legend:
        ax.legend(fontsize=5.5, markerscale=1.5, ncol=1, loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)

for d, name in [("pilot1", "Qwen3.5-9B"), ("pilot_llama", "Llama-3.1-8B")]:
    rows, X = load(d)
    labs = {"language": [r["lang"] for r in rows], "task": [r["task"] for r in rows], "harmful/harmless": [r["group"] for r in rows]}
    fig, axes = plt.subplots(len(LAYERS), 6, figsize=(17, 2.7 * len(LAYERS)), gridspec_kw={"wspace": 0.35, "hspace": 0.15})
    for i, L in enumerate(LAYERS):
        Xs = StandardScaler().fit_transform(X[:, L])
        P = PCA(2, random_state=0).fit_transform(Xs)
        T = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(PCA(50, random_state=0).fit_transform(Xs))
        for j, (meth, Z) in enumerate([("PCA", P), ("t-SNE", T)]):
            for k, (ln, lab) in enumerate(labs.items()):
                ax = axes[i, j * 3 + k]
                scat(ax, Z, lab, "tab20", legend=(i == 0 and j == 1))
                if i == 0:
                    ax.set_title(f"{meth}: {ln}", fontweight="bold")
                if j == 0 and k == 0:
                    ax.set_ylabel(f"layer {L}", fontweight="bold")
    fig.suptitle(f"{name}: last-prompt-token residuals, 640 prompts (16 languages x 10 tasks x 4 seeds). Pilot data, not a finding.", fontweight="bold", y=0.93)
    fig.savefig(OUT / f"fig_clusters_{name.split('-')[0].lower()}.png")
    plt.close(fig)
    print("ok", name)
