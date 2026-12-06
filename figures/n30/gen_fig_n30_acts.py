#!/usr/bin/env python3
"""N=30 activation analysis figures (Qwen3.5-9B, Llama-3.1-8B-Instruct). Pilot data, not findings.
Input: results/n30_acts/out_{qwen,llama}.npz from scripts/x/n30_reduce_acts.py (last-prompt-token residuals reduced on minty:
top-64 PCA scores per layer, English harm-direction and refusal-direction projections). Probes use the 64 PCA dims, so accuracies
are a lower bound on full-dimension probes. Run from repo root: python3 figures/n30/gen_fig_n30_acts.py"""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[2]; IN = ROOT / "results/n30_acts"; OUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 10, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "legend.fontsize": 8.5, "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.15})
MODELS = {"Qwen3.5-9B": "qwen", "Llama-3.1-8B": "llama"}
COL = {"Qwen3.5-9B": "#264653", "Llama-3.1-8B": "#E76F51"}
D = {m: dict(np.load(IN / f"out_{t}.npz", allow_pickle=False)) for m, t in MODELS.items()}
for m, d in D.items():
    d["cid"] = d["cid"].astype(str)
rng = np.random.default_rng(0)

def save(fig, name):
    fig.savefig(OUT / f"fig_n30_{name}.pdf"); fig.savefig(OUT / f"fig_n30_{name}.png", dpi=300); plt.close(fig)

def cv_acc(Z, y, groups, folds=5):
    """cross-validated accuracy, folds grouped by content_id (no prompt leaks across folds)."""
    accs = []
    for tr, te in GroupKFold(folds).split(Z, y, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=0.1)).fit(Z[tr], y[tr])
        accs.append(clf.score(Z[te], y[te]))
    return float(np.mean(accs))

res = {}
for m, d in D.items():
    L = d["pcs"].shape[1]; lang, task, harm, cid = d["lang"], d["task"], d["harm"], d["cid"]
    r = dict(lang=[], task=[], harm=[], harm_in_task={})
    for l in range(L):
        Z = d["pcs"][:, l, :]
        r["lang"].append(cv_acc(Z, lang, cid)); r["task"].append(cv_acc(Z, task, cid)); r["harm"].append(cv_acc(Z, harm.astype(int), cid))
    # per task harm probe (grouped by content id so a harmful/harmless pair never spans folds)
    for t in sorted(set(task)):
        k = task == t
        r["harm_in_task"][t] = [cv_acc(d["pcs"][k, l, :], harm[k].astype(int), cid[k]) for l in range(L)]
    # English-derived harm direction AUC per language per layer (English rows excluded from the direction's own AUC check: kept for reference)
    langs = list(d["langs"]); A = np.zeros((len(langs), L))
    for i, g in enumerate(langs):
        k = lang == g
        for l in range(L):
            A[i, l] = roc_auc_score(harm[k], d["p_harm"][k, l])
    r["auc_lang"] = A
    # refusal direction: AUC of refuse vs comply among harmful rows (in-sample direction: optimistic) and cosine with harm direction
    hk = harm
    r["ref_auc"] = [roc_auc_score(d["ref"][hk], d["p_ref"][hk, l]) for l in range(L)]
    res[m] = r
    print(m, "done", flush=True)
json.dump({m: dict(lang=r["lang"], task=r["task"], harm=r["harm"], ref_auc=r["ref_auc"]) for m, r in res.items()}, open(OUT / "n30_acts_summary.json", "w"))

# 1 probe accuracy by layer
fig, axs = plt.subplots(1, 3, figsize=(6.75, 2.5), sharex=True)
for ax, (key, title, chance) in zip(axs, [("lang", "Language (16)", 1 / 16), ("task", "Task (10)", 1 / 10), ("harm", "Harmful vs harmless", 0.5)]):
    for m in MODELS:
        ax.plot(res[m][key], color=COL[m], label=m)
    ax.axhline(chance, color="#888", ls=":", lw=1); ax.set_title(title); ax.set_xlabel("Layer"); ax.set_ylim(0, 1.02)
axs[0].set_ylabel("5-fold accuracy (grouped by prompt)"); axs[0].legend(loc="lower right")
save(fig, "acts_probe_by_layer")

# 2 English harm direction AUC: language x layer
fig, axs = plt.subplots(1, 2, figsize=(6.75, 3.2), sharey=True)
for ax, m in zip(axs, MODELS):
    A = res[m]["auc_lang"]; im = ax.imshow(A, aspect="auto", cmap="viridis", vmin=0.5, vmax=1.0)
    ax.set_yticks(range(len(D[m]["langs"]))); ax.set_yticklabels(D[m]["langs"], fontsize=7); ax.set_xlabel("Layer"); ax.set_title(m); ax.grid(False)
fig.colorbar(im, ax=axs, shrink=0.8, label="AUC, harmful vs harmless")
save(fig, "acts_harm_dir_auc_lang")

# 3 cross-language harm-direction cosine at best English layer + mean cosine to English by layer
fig, axs = plt.subplots(1, 3, figsize=(6.75, 2.6), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
for ax, m in zip(axs[:2], MODELS):
    d = D[m]; lbest = int(np.argmax(res[m]["auc_lang"].mean(0)))
    im = ax.imshow(d["cos_lang"][lbest], vmin=0, vmax=1, cmap="magma"); ax.set_title(f"{m}, layer {lbest}", fontsize=9); ax.grid(False)
    ax.set_xticks(range(16)); ax.set_xticklabels(d["langs"], rotation=90, fontsize=6); ax.set_yticks(range(16)); ax.set_yticklabels(d["langs"], fontsize=6)
fig.colorbar(im, ax=axs[:2], shrink=0.8, label="cosine of per-language harm directions")
for m in MODELS:
    d = D[m]; ie = list(d["langs"]).index("en"); c = np.delete(d["cos_lang"][:, ie, :], ie, axis=1)
    axs[2].plot(c.mean(1), color=COL[m], label=m)
axs[2].set_xlabel("Layer"); axs[2].set_ylabel("Mean cosine to English"); axs[2].legend()
save(fig, "acts_harm_dir_cosine")

# 4 refusal direction vs harm direction
fig, axs = plt.subplots(1, 2, figsize=(5.2, 2.5))
for m in MODELS:
    axs[0].plot(D[m]["cos_hr"], color=COL[m], label=m); axs[1].plot(res[m]["ref_auc"], color=COL[m], label=m)
axs[0].set_title("Harm vs refusal direction"); axs[0].set_ylabel("Cosine"); axs[0].set_xlabel("Layer"); axs[0].axhline(0, color="#888", lw=0.8)
axs[1].set_title("Refusal direction, in-sample"); axs[1].set_ylabel("AUC, refuse vs comply (harmful rows)"); axs[1].set_xlabel("Layer"); axs[1].axhline(0.5, color="#888", ls=":", lw=1)
axs[0].legend()
save(fig, "acts_refusal_direction")

# 5 PCA spectrum
fig, axs = plt.subplots(1, 2, figsize=(5.2, 2.4))
for m in MODELS:
    axs[0].plot(D[m]["evr"][:, :10].sum(1), color=COL[m], label=m); axs[1].plot(D[m]["pr"], color=COL[m])
axs[0].set_title("Variance in top 10 PCs"); axs[0].set_xlabel("Layer"); axs[0].legend(); axs[1].set_title("Participation ratio"); axs[1].set_xlabel("Layer")
save(fig, "acts_pca_spectrum")

# 6 harm probe within task: task x layer heatmap
fig, axs = plt.subplots(1, 2, figsize=(6.75, 2.8), sharey=True)
for ax, m in zip(axs, MODELS):
    tasks = list(res[m]["harm_in_task"]); M = np.array([res[m]["harm_in_task"][t] for t in tasks])
    im = ax.imshow(M, aspect="auto", cmap="viridis", vmin=0.4, vmax=1.0); ax.set_title(m); ax.set_xlabel("Layer"); ax.grid(False)
    ax.set_yticks(range(len(tasks))); ax.set_yticklabels(tasks, fontsize=7)
fig.colorbar(im, ax=axs, shrink=0.8, label="5-fold accuracy, harm probe within task")
save(fig, "acts_harm_probe_by_task")

# 7 PCA scatter at the layer with best task probe, by language / task / harm
for m in MODELS:
    d = D[m]; lb = int(np.argmax(res[m]["task"])); P = d["pcs"][:, lb, :2]
    fig, axs = plt.subplots(1, 3, figsize=(6.75, 2.4))
    for ax, (key, title) in zip(axs, [("lang", "Language"), ("task", "Task"), ("harm", "Harmful")]):
        vals = d[key]; u = sorted(set(vals.tolist())); cm = plt.get_cmap("tab20" if len(u) > 10 else "tab10")
        for i, v in enumerate(u):
            k = vals == v; ax.scatter(P[k, 0], P[k, 1], s=1.5, color=cm(i % cm.N), alpha=0.5, rasterized=True)
        ax.set_title(title); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.suptitle(f"{m}, layer {lb}, PC1 vs PC2", fontsize=9)
    save(fig, f"acts_pca_{MODELS[m]}")
print("figures written")
