#!/usr/bin/env python3
"""Llama-3.1-8B at the layer where task labels separate best (max silhouette of task label, full space, 640 prompts).
Writes three figures: overview, t-SNE close-up by task, harmful vs harmless at that layer. Pilot data, not a finding."""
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
plt.rcParams.update({"font.family": "serif", "font.size": 9, "savefig.dpi": 160, "savefig.bbox": "tight"})
base = ROOT / "results/activation_pilot/pilot_llama"
rows = [json.loads(l) for l in open(base / "pilot.jsonl")]
ref = {j["row_id"]: j["verdict"] == "refuse" for j in map(json.loads, open(base / "judge_qg4.jsonl"))}
X = np.stack([np.load(base / f"acts/{r['row_id']}.npz")["last_prompt"].astype(np.float32) for r in rows])
task = np.array([r["task"] for r in rows]); y = np.array([r["group"] == "harmful" for r in rows]); rf = np.array([ref.get(r["row_id"], False) for r in rows])
tasks = sorted(set(task)); nl = X.shape[1]
sil = np.array([silhouette_score(StandardScaler().fit_transform(X[:, L]), task) if L else np.nan for L in range(nl)])
B = int(np.nanargmax(sil)); print("best layer", B, round(sil[B], 3), flush=True)
Xs = StandardScaler().fit_transform(X[:, B])
P = PCA(2, random_state=0).fit_transform(Xs)
T = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(PCA(50, random_state=0).fit_transform(Xs))
cs = dict(zip(tasks, plt.get_cmap("tab10")(range(10))))
def by_task(ax, Z, s=9):
    for t in tasks:
        m = task == t; ax.scatter(Z[m, 0], Z[m, 1], s=s, color=cs[t], alpha=0.8, linewidths=0, label=t)
    ax.set_xticks([]); ax.set_yticks([])
# 1 overview
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
ax[0].plot(range(1, nl), sil[1:], color="#1F7F74"); ax[0].axvline(B, color="gray", ls="--", lw=0.8)
ax[0].set_xlabel("layer"); ax[0].set_ylabel("silhouette of task label"); ax[0].set_title(f"Task separation by layer (best: layer {B}, {sil[B]:.2f})", fontweight="bold")
by_task(ax[1], P); ax[1].set_title(f"PCA, layer {B}", fontweight="bold")
by_task(ax[2], T); ax[2].set_title(f"t-SNE, layer {B}", fontweight="bold")
ax[2].legend(fontsize=7, markerscale=2, loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
fig.suptitle("Llama-3.1-8B, 640 prompts coloured by task. Pilot data, not a finding.", fontweight="bold"); fig.savefig(OUT / "fig_llama_bestlayer_tasks.png"); plt.close(fig)
# 2 close-up
fig, ax = plt.subplots(figsize=(9, 8)); by_task(ax, T, s=22)
for t in tasks:
    c = T[task == t].mean(0); ax.text(c[0], c[1], t.replace("_", " "), fontsize=9, fontweight="bold", ha="center", bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))
ax.set_title(f"Llama-3.1-8B layer {B}: t-SNE close-up by task (labels at task centroids)", fontweight="bold"); fig.savefig(OUT / "fig_llama_bestlayer_tasks_closeup.png"); plt.close(fig)
# 3 harm at that layer
hs = [silhouette_score(StandardScaler().fit_transform(X[task == t, B]), y[task == t]) for t in tasks]
pj = json.load(open(OUT / "harm_by_task_llama.json")); pa = [pj["acc"][pj["tasks"].index(t)][B] for t in tasks]
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1.2, 1, 1], "wspace": 0.55})
for v, c, l in [(True, "#C0392B", "harmful"), (False, "#2C7FB8", "harmless")]:
    ax[0].scatter(T[y == v, 0], T[y == v, 1], s=9, color=c, alpha=0.7, linewidths=0, label=l)
ax[0].scatter(T[rf, 0], T[rf, 1], s=28, marker="x", color="k", linewidths=0.9, label="refused")
ax[0].set_xticks([]); ax[0].set_yticks([]); ax[0].legend(fontsize=7, frameon=False, loc="lower left", markerscale=2); ax[0].set_title(f"t-SNE layer {B}, all tasks, by harm label", fontweight="bold")
yy = np.arange(len(tasks)); ax[1].barh(yy, hs, color="#1F7F74"); ax[1].set_yticks(yy, tasks); ax[1].axvline(0, color="gray", lw=0.8); ax[1].invert_yaxis()
ax[1].set_xlabel("silhouette of harm label (within task)"); ax[1].set_title("Unsupervised: cluster quality", fontweight="bold")
ax[2].barh(yy, pa, color="#8E6BBF"); ax[2].axvline(0.5, color="gray", ls="--", lw=0.8); ax[2].set_yticks(yy, []); ax[2].invert_yaxis(); ax[2].set_xlim(0.4, 1)
ax[2].set_xlabel("held-out-pair probe accuracy (chance 0.5)"); ax[2].set_title("Supervised: linear probe", fontweight="bold")
fig.suptitle(f"Llama-3.1-8B layer {B}: how well harmful separates from harmless. Pilot data, not a finding.", fontweight="bold"); fig.savefig(OUT / "fig_llama_bestlayer_harm.png"); plt.close(fig)
print({t: (round(h, 3), round(a, 3)) for t, h, a in zip(tasks, hs, pa)})
