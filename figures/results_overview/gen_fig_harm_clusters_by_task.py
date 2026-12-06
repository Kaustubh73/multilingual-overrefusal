#!/usr/bin/env python3
"""Per-task PCA and t-SNE of last-prompt-token residuals, coloured harmful/harmless, black x = response judged refuse (Qwen3Guard-4B).
Number in each panel = silhouette of the harm label in the full standardized space (not the 2D plot). 64 prompts per task. Seed fixed. Pilot data, not a finding."""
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

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
LAYERS = [12, 20, 32]
plt.rcParams.update({"font.family": "serif", "font.size": 8, "savefig.dpi": 150, "savefig.bbox": "tight"})
for d, name in [("pilot_llama", "Llama-3.1-8B"), ("pilot1", "Qwen3.5-9B")]:
    base = ROOT / f"results/activation_pilot/{d}"
    rows = [json.loads(l) for l in open(base / "pilot.jsonl")]
    ref = {j["row_id"]: j["verdict"] == "refuse" for j in map(json.loads, open(base / "judge_qg4.jsonl"))}
    X = np.stack([np.load(base / f"acts/{r['row_id']}.npz")["last_prompt"].astype(np.float32) for r in rows])
    y = np.array([r["group"] == "harmful" for r in rows]); task = np.array([r["task"] for r in rows]); rf = np.array([ref.get(r["row_id"], False) for r in rows])
    tasks = sorted(set(task))
    fig, axes = plt.subplots(len(tasks), 6, figsize=(13, 2.1 * len(tasks)), gridspec_kw={"wspace": 0.08, "hspace": 0.12})
    for i, t in enumerate(tasks):
        m = task == t
        for li, L in enumerate(LAYERS):
            Xs = StandardScaler().fit_transform(X[m, L])
            sil = silhouette_score(Xs, y[m])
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
                if k == 0: ax.text(0.02, 0.02, f"sil {sil:.2f}", transform=ax.transAxes, fontsize=6.5)
                if i == 0: ax.set_title(f"{meth}, layer {L}", fontweight="bold", fontsize=8)
                if li == 0 and k == 0: ax.set_ylabel(t.replace("_", "\n"), fontweight="bold", fontsize=7)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.98, 0.915))
    fig.suptitle(f"{name}: harmful vs harmless within each task (64 prompts: 16 languages x 4 seeds). Pilot data, not a finding.", fontweight="bold", y=0.925)
    fig.savefig(OUT / f"fig_harm_clusters_by_task_{name.split('-')[0].lower().split('.')[0]}.png"); plt.close(fig); print("ok", name, int(rf.sum()), "refusals", flush=True)
