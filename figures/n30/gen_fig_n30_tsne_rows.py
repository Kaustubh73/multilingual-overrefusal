#!/usr/bin/env python3
"""Regenerate the 3-row t-SNE grids (language / task / harm) with correct draw order.

Fixes vs figures/n30/gen_fig_n30_acts2.py emb_fig:
  1. Categories were plotted in sorted order, so later labels overpainted earlier ones
     (harm row looked almost all orange). Use a single random permutation for draw order.
  2. Axes used default aspect, which can exaggerate a diamond silhouette. Use equal aspect.
  3. Title records that draw order is randomized.

Embeddings: reuse results/n30_acts/cache_x_full.pkl['tsne'] if present (same coords as the
published fig_n30_x_tsne_*), else fit sklearn TSNE (perplexity 30, init pca, seed 0).
Input PCs: results/n30_acts/out_{qwen,llama}.npz. Pilot data, not findings.

Run from repo root:
  .venv/bin/python figures/n30/gen_fig_n30_tsne_rows.py
"""
from pathlib import Path
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parents[2]
IN = ROOT / "results/n30_acts"
OUT = Path(__file__).resolve().parent
MODELS = {"Qwen3.5-9B": "qwen", "Llama-3.1-8B": "llama"}
EMB_LAYERS = [4, 12, 17, 24, 32]
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "legend.fontsize": 8, "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
})

D = {}
for m, t in MODELS.items():
    z = dict(np.load(IN / f"out_{t}.npz", allow_pickle=False))
    o = np.argsort(z["row_ids"])
    for k in ["pcs", "lang", "task", "harm", "row_ids"]:
        z[k] = z[k][o]
    D[m] = z
LANGS = sorted(set(D["Qwen3.5-9B"]["lang"].tolist()))
TASKS = sorted(set(D["Qwen3.5-9B"]["task"].tolist()))
assert all(len(D[m]["pcs"]) == 9600 for m in MODELS)

CACHE_F = IN / "cache_x_full.pkl"
CACHE = pickle.load(open(CACHE_F, "rb")) if CACHE_F.exists() else {}
E = CACHE.get("tsne")
if E is None:
    print("no cached tsne; fitting...", flush=True)
    E = {}
    for m in MODELS:
        for l in EMB_LAYERS:
            X = D[m]["pcs"][:, l, :]
            E[(m, l)] = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(X)
            print("fitted", m, l, flush=True)
    CACHE["tsne"] = E
    pickle.dump(CACHE, open(CACHE_F, "wb"))
else:
    print("reusing cached tsne embeddings", flush=True)

rng = np.random.default_rng(0)
# one shared permutation so colour rows share the same overpaint structure
ORDER = rng.permutation(9600)


def colours(key, y):
    if key == "harm":
        # tab10: 0=blue-ish, 1=orange — match prior legend
        cmap = plt.get_cmap("tab10")
        return np.array([cmap(1 if v else 0) for v in y])
    names = LANGS if key == "lang" else TASKS
    cmap = plt.get_cmap("tab20" if key == "lang" else "tab10")
    idx = {v: i for i, v in enumerate(names)}
    return np.array([cmap(idx[v] % cmap.N) for v in y])


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print("saved", name, flush=True)


for m in MODELS:
    fig, axs = plt.subplots(3, 5, figsize=(7.6, 4.8))
    for r, (key, ylabel) in enumerate([
        ("lang", "Language"),
        ("task", "Task"),
        ("harm", "Harm label"),
    ]):
        y = D[m][key]
        c = colours(key, y)
        for col, l in enumerate(EMB_LAYERS):
            ax = axs[r, col]
            P = E[(m, l)]
            ax.scatter(
                P[ORDER, 0], P[ORDER, 1], s=1.0, c=c[ORDER],
                alpha=0.45, linewidths=0, rasterized=True,
            )
            ax.set_aspect("equal", adjustable="datalim")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if r == 0:
                ax.set_title(f"layer {l}", fontsize=8.5)
            if r == 2:
                ax.set_xlabel("t-SNE 1")
            if col == 0:
                ax.set_ylabel(f"{ylabel}\nt-SNE 2")
    hl = [
        plt.Line2D([], [], marker="o", ls="", color=plt.get_cmap("tab10")(i), label=lab, markersize=4)
        for i, lab in enumerate(["harmless", "harmful"])
    ]
    fig.legend(handles=hl, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04), fontsize=8, title="Bottom row: harm label")
    fig.suptitle(
        f"{m}: Corrected t-SNE of 64-PC last-token residuals (randomized draw order); rows: language, task, harm",
        fontsize=8.5, y=0.99,
    )
    save(fig, f"fig_n30_tsne_corrected_{MODELS[m]}")

print("done", flush=True)
