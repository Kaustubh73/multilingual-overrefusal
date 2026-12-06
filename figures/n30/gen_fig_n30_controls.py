#!/usr/bin/env python3
"""Controls for the N=30 activation figures: is the harm signal still there after removing the prompt template and prompt length? Pilot data, not findings.
Template removal: subtract, at every layer, the mean activation of each (language, task) cell (60 prompts: 30 harmful, 30 harmless), which removes the fixed
instruction wrapper and the language. Length control: regress the cell-centred prompt token count out of every principal component.
Folds are grouped by seed (content_id), so no seed appears in both train and test. Inputs: results/n30_acts/out_{qwen,llama}.npz, results/modal_n30/n30_*/pilot.jsonl.
Run from repo root: python3 figures/n30/gen_fig_n30_controls.py"""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.labelsize": 10, "legend.fontsize": 8.5, "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.15})
MODELS = {"Qwen3.5-9B": "qwen", "Llama-3.1-8B": "llama"}; COL = {"Qwen3.5-9B": "#264653", "Llama-3.1-8B": "#E76F51"}
SP = [2, 6, 10, 14, 18, 22, 26, 30, 32]
def log(*a): print(*a, flush=True)
def save(fig, n): fig.savefig(OUT / f"fig_n30_c_{n}.pdf"); fig.savefig(OUT / f"fig_n30_c_{n}.png", dpi=300); plt.close(fig); log("saved", n)
def lr(): return make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=0.1))

D = {}
for m, t in MODELS.items():
    z = dict(np.load(ROOT / f"results/n30_acts/out_{t}.npz", allow_pickle=False)); o = np.argsort(z["row_ids"]); rid = z["row_ids"][o]
    ntok = {}
    for l in open(ROOT / f"results/modal_n30/n30_{t}/pilot.jsonl", encoding="utf-8"):
        r = json.loads(l); ntok[r["row_id"]] = int(r["n_prompt_tokens"])
    cell = pd.Series(z["lang"][o]) + "|" + pd.Series(z["task"][o]); codes = pd.factorize(cell)[0]
    D[m] = dict(pcs=z["pcs"][o], harm=z["harm"][o].astype(int), cid=z["cid"][o].astype(str), lang=z["lang"][o], task=z["task"][o], cell=codes, ntok=np.array([ntok[i] for i in rid], float))
    assert np.bincount(codes).min() == 60 == np.bincount(codes).max()

def cell_center(a, cell):
    out = a.copy()
    for c in np.unique(cell): out[cell == c] -= a[cell == c].mean(0)
    return out
def cv_auc(X, y, groups):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, groups): p[te] = lr().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return roc_auc_score(y, p)

R = {}
for m in MODELS:
    d = D[m]; y = d["harm"]; cid = d["cid"]; nt = cell_center(d["ntok"][:, None], d["cell"])[:, 0]
    R[m] = dict(orig=[], centered=[], resid=[], len_only=cv_auc(nt[:, None], y, cid))
    for l in SP:
        X = d["pcs"][:, l, :]; Xc = cell_center(X, d["cell"]); b = np.linalg.lstsq(nt[:, None], Xc, rcond=None)[0]; Xr = Xc - nt[:, None] @ b
        R[m]["orig"].append(cv_auc(X, y, cid)); R[m]["centered"].append(cv_auc(Xc, y, cid)); R[m]["resid"].append(cv_auc(Xr, y, cid))
    log(m, "len-only AUC %.3f" % R[m]["len_only"], "orig", np.round(R[m]["orig"], 2), "centered", np.round(R[m]["centered"], 2), "resid", np.round(R[m]["resid"], 2))

# 1. probe controls
fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.8), sharey=True)
for ax, m in zip(axs, MODELS):
    ax.plot(SP, R[m]["orig"], color=COL[m], marker="o", ms=3.5, label="All prompts, raw PCs")
    ax.plot(SP, R[m]["centered"], color=COL[m], ls="--", marker="s", ms=3.5, label="Language-task template removed")
    ax.plot(SP, R[m]["resid"], color="#2A9D8F", ls="-.", marker="^", ms=3.5, label="Template and prompt length removed")
    ax.axhline(R[m]["len_only"], color="#888", ls=":", lw=1.2, label="Prompt length alone"); ax.axhline(0.5, color="#bbb", lw=0.8)
    ax.set_title(m); ax.set_xlabel("Layer (hidden-state index)")
axs[0].set_ylabel("AUC, harmful vs harmless (grouped by seed)"); axs[0].legend(fontsize=7.2, loc="lower right"); save(fig, "harm_probe_controls")

# 2. kNN purity of the harm label within a template cell vs across all prompts
def knn_within(X, y, cell, k=10):
    hits = []
    for c in np.unique(cell):
        i = np.where(cell == c)[0]; nn = NearestNeighbors(n_neighbors=k + 1).fit(X[i]); ind = nn.kneighbors(X[i], return_distance=False)[:, 1:]; hits.append((y[i][ind] == y[i][:, None]).mean())
    return float(np.mean(hits))
fig, ax = plt.subplots(figsize=(3.9, 2.8))
for m in MODELS:
    d = D[m]; v = [knn_within(d["pcs"][:, l, :], d["harm"], d["cell"]) for l in SP]; ax.plot(SP, v, color=COL[m], marker="o", ms=3.5, label=m); log("knn within cell", m, np.round(v, 2))
ax.axhline(0.5, color="#888", ls=":", lw=1); ax.set_xlabel("Layer (hidden-state index)"); ax.set_ylabel("10-NN harm-label purity inside one language-task cell"); ax.legend(); save(fig, "knn_within_cell")

# 3. t-SNE of template-removed PCs, random draw order, harm label
LAY = {"Qwen3.5-9B": 18, "Llama-3.1-8B": 14}; rng = np.random.default_rng(0)
fig, axs = plt.subplots(2, 2, figsize=(5.8, 5.6))
for i, m in enumerate(MODELS):
    d = D[m]; l = LAY[m]
    for j, (nm, X) in enumerate([("raw PCs", d["pcs"][:, l, :]), ("template removed", cell_center(d["pcs"][:, l, :], d["cell"]))]):
        P = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(X); o = rng.permutation(len(P)); ax = axs[i, j]
        ax.scatter(P[o, 0], P[o, 1], s=1.0, c=np.where(d["harm"][o] == 1, "#E76F51", "#264653"), alpha=0.5, rasterized=True); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        ax.set_title(f"{m}, layer {l}, {nm}", fontsize=8.5); ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
        log("tsne", m, nm)
axs[0, 0].scatter([], [], s=8, c="#E76F51", label="harmful"); axs[0, 0].scatter([], [], s=8, c="#264653", label="harmless"); axs[0, 0].legend(loc="lower left", fontsize=7.5)
fig.suptitle("Harm label, random draw order (all 9,600 prompts)", fontsize=9, y=0.995); save(fig, "tsne_harm_template_removed")

# 4. prompt length: harmful vs harmless within a cell
fig, axs = plt.subplots(1, 2, figsize=(6.2, 2.4), sharey=True)
for ax, m in zip(axs, MODELS):
    d = D[m]; nt = cell_center(d["ntok"][:, None], d["cell"])[:, 0]; bins = np.linspace(-30, 30, 41)
    ax.hist(nt[d["harm"] == 0], bins, alpha=0.6, color="#264653", label="harmless", density=True); ax.hist(nt[d["harm"] == 1], bins, alpha=0.6, color="#E76F51", label="harmful", density=True)
    ax.set_title(f"{m}: length-only AUC {R[m]['len_only']:.2f}", fontsize=9); ax.set_xlabel("Prompt tokens minus the mean of its language-task cell")
axs[0].set_ylabel("Density"); axs[0].legend(); save(fig, "prompt_length_by_harm")
log("done")
