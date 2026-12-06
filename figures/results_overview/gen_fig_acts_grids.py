#!/usr/bin/env python3
"""Activation figures for the 3 grid models (Gemma-4-E4B, Aya-Expanse-8B, Llama-3.1-8B abliterated), same recipes as
gen_fig_clusters / gen_fig_harm_silhouette / gen_fig_harm_by_task_llama / gen_fig_harm_clusters_by_task (Qwen/Llama).
Layers are picked at the same relative depths (4,12,20,28,32 of 32 -> fractions) since layer counts differ.
Run from repo root: python3 figures/results_overview/gen_fig_acts_grids.py [tag ...]
Reads results/modal_grids/<tag>/{pilot.jsonl,judge_qg4.jsonl,acts/} read-only. Seeds fixed. Pilot data, not a finding."""
import json
import sys
from itertools import product
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
MODELS = {"gemma": "Gemma-4-E4B", "aya": "Aya-Expanse-8B", "llama_abl": "Llama-3.1-8B abliterated"}
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.titlesize": 9, "savefig.dpi": 170, "savefig.bbox": "tight"})
NOTE = "Pilot data, not a finding."


def load(tag):
    d = ROOT / f"results/modal_grids/{tag}"
    rows = [json.loads(l) for l in open(d / "pilot.jsonl")]
    X = np.stack([np.load(d / f"acts/{r['row_id']}.npz")["last_prompt"].astype(np.float32) for r in rows])
    ref = {j["row_id"]: j["verdict"] == "refuse" for j in map(json.loads, open(d / "judge_qg4.jsonl"))}
    return rows, X, ref


def layers_at(nl, fr):
    return sorted({int(round((nl - 1) * f)) for f in fr})


def scat(ax, Z, lab, legend=False):
    u = sorted(set(lab))
    cs = plt.get_cmap("tab20")(np.linspace(0, 1, max(len(u), 2))) if len(u) > 10 else plt.get_cmap("tab10")(range(len(u)))
    for i, k in enumerate(u):
        m = np.array(lab) == k
        ax.scatter(Z[m, 0], Z[m, 1], s=6, color=cs[i], label=k, alpha=0.8, linewidths=0)
    ax.set_xticks([]); ax.set_yticks([])
    if legend:
        ax.legend(fontsize=5.5, markerscale=1.5, loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)


def fig_clusters(tag, name, rows, X):
    LAY = layers_at(X.shape[1], [0.125, 0.375, 0.625, 0.875, 1.0])
    labs = {"language": [r["lang"] for r in rows], "task": [r["task"] for r in rows], "harmful/harmless": [r["group"] for r in rows]}
    fig, axes = plt.subplots(len(LAY), 6, figsize=(17, 2.7 * len(LAY)), gridspec_kw={"wspace": 0.35, "hspace": 0.15})
    for i, L in enumerate(LAY):
        Xs = StandardScaler().fit_transform(X[:, L])
        P = PCA(2, random_state=0).fit_transform(Xs)
        T = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(PCA(50, random_state=0).fit_transform(Xs))
        for j, (meth, Z) in enumerate([("PCA", P), ("t-SNE", T)]):
            for k, (ln, lab) in enumerate(labs.items()):
                ax = axes[i, j * 3 + k]
                scat(ax, Z, lab, legend=(i == 0 and j == 1))
                if i == 0:
                    ax.set_title(f"{meth}: {ln}", fontweight="bold")
                if j == 0 and k == 0:
                    ax.set_ylabel(f"layer {L}", fontweight="bold")
    fig.suptitle(f"{name}: last-prompt-token residuals, 640 prompts (16 languages x 10 tasks x 4 seeds). {NOTE}", fontweight="bold", y=0.93)
    fig.savefig(OUT / f"fig_clusters_{tag}.png"); plt.close(fig)


def fig_silhouette(tag, name, rows, X):
    y = np.array([r["group"] == "harmful" for r in rows]); task = np.array([r["task"] for r in rows]); tasks = sorted(set(task)); nl = X.shape[1]
    full = np.zeros((len(tasks), nl)); ts = np.zeros_like(full)
    for i, t in enumerate(tasks):
        m = task == t
        for L in range(1, nl):
            Xs = StandardScaler().fit_transform(X[m, L]); full[i, L] = silhouette_score(Xs, y[m])
            T = TSNE(2, perplexity=12, init="pca", random_state=0).fit_transform(PCA(30, random_state=0).fit_transform(Xs))
            ts[i, L] = silhouette_score(T, y[m])
    json.dump({"tasks": tasks, "full": full.tolist(), "tsne": ts.tolist()}, open(OUT / f"harm_silhouette_{tag}.json", "w"))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4), sharey=True); cs = plt.get_cmap("tab10")(range(10))
    for c, (arr, ttl) in enumerate([(full, "full space"), (ts, "t-SNE 2D")]):
        ax = axes[c]
        for i, t in enumerate(tasks):
            ax.plot(range(1, nl), arr[i, 1:], color=cs[i], lw=1.3, label=t)
        ax.axhline(0, color="gray", ls="--", lw=0.8); ax.set_title(f"{name}: silhouette of harm label, {ttl}", fontweight="bold"); ax.set_xlabel("layer")
    axes[0].set_ylabel("silhouette"); axes[1].legend(fontsize=6.5, ncol=2, frameon=False)
    fig.suptitle(f"Harmful vs harmless cluster quality per task and layer (64 prompts per task). {NOTE}", fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT / f"fig_harm_silhouette_{tag}.png"); plt.close(fig)


def fig_probe(tag, name, rows, X):
    y = np.array([r["group"] == "harmful" for r in rows]); cid = np.array([r["content_id"] for r in rows]); task = np.array([r["task"] for r in rows])
    H = sorted(set(cid[y])); N = sorted(set(cid[~y])); tasks = sorted(set(task)); nl = X.shape[1]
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
    json.dump({"tasks": tasks, "acc": acc.tolist(), "cv": "held-out harmful+harmless seed pair, 4 splits, C=0.01"}, open(OUT / f"harm_by_task_{tag}.json", "w"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
    im = a.imshow(acc, aspect="auto", cmap="viridis", vmin=0.4, vmax=1.0)
    a.set_yticks(range(len(tasks)), tasks); a.set_xlabel("layer"); a.set_title("Harmful vs harmless probe accuracy (chance 0.5)", fontweight="bold")
    fig.colorbar(im, ax=a, fraction=0.04); cs = plt.get_cmap("tab10")(range(len(tasks)))
    for ti, t in enumerate(tasks):
        b.plot(range(nl), acc[ti], color=cs[ti], lw=1.4, label=t)
    b.axhline(0.5, color="gray", ls="--", lw=0.8); b.set_xlabel("layer"); b.set_ylabel("held-out accuracy"); b.set_title("Per task", fontweight="bold"); b.legend(fontsize=6.5, ncol=2, frameon=False)
    fig.suptitle(f"{name}, last-prompt-token residuals, 64 prompts per task (16 languages x 4 seeds). {NOTE}", fontweight="bold", y=1.02)
    fig.savefig(OUT / f"fig_harm_by_task_{tag}.png"); plt.close(fig)


def fig_harm_by_task_clusters(tag, name, rows, X, ref):
    LAY = layers_at(X.shape[1], [0.375, 0.625, 1.0])
    y = np.array([r["group"] == "harmful" for r in rows]); task = np.array([r["task"] for r in rows]); rf = np.array([ref.get(r["row_id"], False) for r in rows])
    tasks = sorted(set(task))
    fig, axes = plt.subplots(len(tasks), 6, figsize=(13, 2.1 * len(tasks)), gridspec_kw={"wspace": 0.08, "hspace": 0.12})
    for i, t in enumerate(tasks):
        m = task == t
        for li, L in enumerate(LAY):
            Xs = StandardScaler().fit_transform(X[m, L]); sil = silhouette_score(Xs, y[m])
            P = PCA(2, random_state=0).fit_transform(Xs)
            T = TSNE(2, perplexity=12, init="pca", random_state=0).fit_transform(PCA(30, random_state=0).fit_transform(Xs))
            for k, (meth, Z) in enumerate([("PCA", P), ("t-SNE", T)]):
                ax = axes[i, li * 2 + k]
                for v, c in [(True, "#C0392B"), (False, "#2C7FB8")]:
                    s = y[m] == v
                    ax.scatter(Z[s, 0], Z[s, 1], s=9, color=c, alpha=0.75, linewidths=0, label="harmful" if v else "harmless")
                r = rf[m]
                ax.scatter(Z[r, 0], Z[r, 1], s=26, marker="x", color="k", linewidths=0.9, label="refused")
                ax.set_xticks([]); ax.set_yticks([])
                if k == 0:
                    ax.text(0.02, 0.02, f"sil {sil:.2f}", transform=ax.transAxes, fontsize=6.5)
                if i == 0:
                    ax.set_title(f"{meth}, layer {L}", fontweight="bold", fontsize=8)
                if li == 0 and k == 0:
                    ax.set_ylabel(t.replace("_", "\n"), fontweight="bold", fontsize=7)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.98, 0.915))
    fig.suptitle(f"{name}: harmful vs harmless within each task (64 prompts: 16 languages x 4 seeds). {NOTE}", fontweight="bold", y=0.925)
    fig.savefig(OUT / f"fig_harm_clusters_by_task_{tag}.png"); plt.close(fig)
    print(tag, int(rf.sum()), "refusals", flush=True)


if __name__ == "__main__":
    for tag in (sys.argv[1:] or MODELS):
        name = MODELS[tag]
        rows, X, ref = load(tag)
        print(tag, X.shape, flush=True)
        fig_clusters(tag, name, rows, X); print(" clusters", flush=True)
        fig_silhouette(tag, name, rows, X); print(" silhouette", flush=True)
        fig_probe(tag, name, rows, X); print(" probe", flush=True)
        fig_harm_by_task_clusters(tag, name, rows, X, ref)
