#!/usr/bin/env python3
"""Best-layer t-SNE close-ups with class boundaries for language / task / harm.

Best layer = peak silhouette of that label in the 64-PC space (from cache_x_full geom).
For each panel: t-SNE of that layer, random draw order, soft 2D logistic decision regions,
convex-hull outlines per class, and centroid labels (lang/task).

Pilot data, not findings. Run from repo root:
  .venv/bin/python figures/n30/gen_fig_n30_tsne_best_boundaries.py
"""
from pathlib import Path
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from scipy.spatial import ConvexHull
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
IN = ROOT / "results/n30_acts"
OUT = Path(__file__).resolve().parent
MODELS = {"Qwen3.5-9B": "qwen", "Llama-3.1-8B": "llama"}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10, "axes.titlesize": 10, "axes.titleweight": "bold",
    "legend.fontsize": 7.5, "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
})

CACHE_F = IN / "cache_x_full.pkl"
CACHE = pickle.load(open(CACHE_F, "rb"))
G = CACHE["geom"]
LAYERS = list(range(1, 33))  # geom arrays are indexed over layers 1..32

D = {}
for m, t in MODELS.items():
    z = dict(np.load(IN / f"out_{t}.npz", allow_pickle=False))
    o = np.argsort(z["row_ids"])
    for k in ["pcs", "lang", "task", "harm", "row_ids"]:
        z[k] = z[k][o]
    D[m] = z

LANGS = sorted(set(D["Qwen3.5-9B"]["lang"].tolist()))
TASKS = sorted(set(D["Qwen3.5-9B"]["task"].tolist()))
rng = np.random.default_rng(0)
ORDER = rng.permutation(9600)

BEST = {}
for m in MODELS:
    BEST[m] = {
        "lang": LAYERS[int(np.argmax(G[m]["sil_lang"]))],
        "task": LAYERS[int(np.argmax(G[m]["sil_task"]))],
        "harm": LAYERS[int(np.argmax(G[m]["sil_harm"]))],
    }
    print(m, BEST[m], flush=True)

EMB = CACHE.setdefault("tsne_best_boundary", {})


def get_emb(m, layer):
    key = (m, int(layer))
    if key not in EMB:
        print("fitting t-SNE", m, layer, flush=True)
        X = D[m]["pcs"][:, layer, :]
        EMB[key] = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(X)
        CACHE["tsne_best_boundary"] = EMB
        pickle.dump(CACHE, open(CACHE_F, "wb"))
    return EMB[key]


def class_colors(key, y):
    if key == "harm":
        cm = plt.get_cmap("tab10")
        return np.array([cm(1 if v else 0) for v in y]), ["harmless", "harmful"], [False, True]
    names = LANGS if key == "lang" else TASKS
    cm = plt.get_cmap("tab20" if key == "lang" else "tab10")
    idx = {v: i for i, v in enumerate(names)}
    return np.array([cm(idx[v] % cm.N) for v in y]), names, names


def draw_panel(ax, P, y, key, title):
    colors, names, order_names = class_colors(key, y)
    # encode labels for classifier
    if key == "harm":
        y_enc = y.astype(int)
        name_by_code = {0: "harmless", 1: "harmful"}
    else:
        name_by_code = {i: n for i, n in enumerate(names)}
        y_enc = np.array([names.index(v) for v in y])

    # soft decision regions in the 2D map (illustrative of 2D separability)
    pad = 0.08 * max(float(np.ptp(P[:, 0])), float(np.ptp(P[:, 1])))
    xmin, xmax = float(P[:, 0].min()) - pad, float(P[:, 0].max()) + pad
    ymin, ymax = float(P[:, 1].min()) - pad, float(P[:, 1].max()) + pad
    xx, yy = np.meshgrid(
        np.linspace(xmin, xmax, 280),
        np.linspace(ymin, ymax, 280),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, C=1.0),
    ).fit(P, y_enc)
    zz = clf.predict(grid).reshape(xx.shape)
    n_cls = len(name_by_code)
    if key == "lang":
        base = plt.get_cmap("tab20")(np.linspace(0, 1, max(n_cls, 2)))
    elif key == "task":
        base = plt.get_cmap("tab10")(np.linspace(0, 1, max(n_cls, 2)))
    else:
        base = np.array([plt.get_cmap("tab10")(0), plt.get_cmap("tab10")(1)])
    cmap = ListedColormap(base[:n_cls])
    ax.contourf(xx, yy, zz, levels=np.arange(n_cls + 1) - 0.5, cmap=cmap, alpha=0.18, zorder=0)
    ax.contour(xx, yy, zz, levels=np.arange(n_cls) + 0.5, colors="0.35", linewidths=0.4, alpha=0.55, zorder=1)

    # points
    ax.scatter(P[ORDER, 0], P[ORDER, 1], s=2.5, c=colors[ORDER], alpha=0.55, linewidths=0, rasterized=True, zorder=2)

    # convex hull boundaries + centroid labels
    for code, name in name_by_code.items():
        mask = y_enc == code
        pts = P[mask]
        if len(pts) < 3:
            continue
        try:
            hull = ConvexHull(pts)
            poly = pts[hull.vertices]
            poly = np.vstack([poly, poly[0]])
            col = base[code % len(base)]
            ax.plot(poly[:, 0], poly[:, 1], color=col, lw=1.1, alpha=0.95, zorder=3)
        except Exception:
            pass
        cxy = pts.mean(0)
        if key != "harm":
            ax.text(cxy[0], cxy[1], str(name), fontsize=5.5, ha="center", va="center",
                    color="0.1", alpha=0.9, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.65))
        else:
            ax.text(cxy[0], cxy[1], name, fontsize=8, ha="center", va="center",
                    fontweight="bold", color=col, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.7))

    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_title(title, fontsize=9.5)
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print("saved", name, flush=True)


# one figure per model: 3 panels
for m in MODELS:
    fig, axs = plt.subplots(1, 3, figsize=(11.2, 3.7))
    for ax, key, label in zip(axs, ["lang", "task", "harm"], ["Language", "Task", "Harmful vs harmless"]):
        layer = BEST[m][key]
        sil = float(np.max(G[m][f"sil_{key if key != 'harm' else 'harm'}"]))
        P = get_emb(m, layer)
        y = D[m]["harm"] if key == "harm" else D[m][key]
        draw_panel(ax, P, y, key, f"{label}\nbest layer {layer} (silhouette {sil:.3f})")
    fig.suptitle(
        f"{m}: best-layer t-SNE with class boundaries (hull + 2D logistic regions; randomized draw order)",
        fontsize=10, y=1.02,
    )
    fig.tight_layout()
    save(fig, f"fig_n30_tsne_best_boundaries_{MODELS[m]}")

# also a 2x3 overview (rows = models)
fig, axs = plt.subplots(2, 3, figsize=(11.2, 7.2))
for r, m in enumerate(MODELS):
    for c, (key, label) in enumerate([("lang", "Language"), ("task", "Task"), ("harm", "Harm")]):
        layer = BEST[m][key]
        sil = float(np.max(G[m][f"sil_{key if key != 'harm' else 'harm'}"]))
        P = get_emb(m, layer)
        y = D[m]["harm"] if key == "harm" else D[m][key]
        draw_panel(axs[r, c], P, y, key, f"{m}: {label}, L{layer} (sil {sil:.3f})")
fig.suptitle(
    "Best-layer t-SNE boundaries by grouping (silhouette peak in 64-PC space)",
    fontsize=11, y=0.995,
)
fig.tight_layout()
save(fig, "fig_n30_tsne_best_boundaries_both")

print("BEST", BEST, flush=True)
print("done", flush=True)
