#!/usr/bin/env python3
"""N=30 extra figures: N=30 counterparts of the 640-row pilot figures (clustering, probe generalisation, CKA/RSA, refusal heatmaps).
Pilot data, not findings. Input: results/n30_acts/out_{qwen,llama}.npz (top-64 PCA scores of the last-prompt-token residual per layer, plus
English harm / refusal direction projections; see scripts/x/n30_reduce_acts.py). All geometry and probes use these 64 dimensions, so
values differ from full-dimension numbers. Layer 0 is skipped (identical last token). Run from repo root:
python3 figures/n30/gen_fig_n30_acts2.py. Heavy results are cached in results/n30_acts/cache_x_full.pkl."""
from pathlib import Path
import pickle, sys, warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, roc_auc_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
try:
    import umap
except Exception:
    umap = None
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]; IN = ROOT / "results/n30_acts"; OUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 10, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "axes.labelsize": 10, "legend.fontsize": 8, "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.15})
MODELS = {"Qwen3.5-9B": "qwen", "Llama-3.1-8B": "llama"}
COL = {"Qwen3.5-9B": "#264653", "Llama-3.1-8B": "#E76F51"}
D = {}
for m, t in MODELS.items():
    z = dict(np.load(IN / f"out_{t}.npz", allow_pickle=False)); o = np.argsort(z["row_ids"])
    for k in ["pcs", "p_harm", "p_ref", "lang", "task", "harm", "ref", "trunc", "cid", "row_ids"]:
        z[k] = z[k][o]
    z["cid"] = z["cid"].astype(str); D[m] = z
assert (D["Qwen3.5-9B"]["row_ids"] == D["Llama-3.1-8B"]["row_ids"]).all()
LANGS = list(D["Qwen3.5-9B"]["langs"]); TASKS = sorted(set(D["Qwen3.5-9B"]["task"].tolist())); L = D["Qwen3.5-9B"]["pcs"].shape[1]
LAYERS = list(range(1, L))                      # 1..32
SPARSE = [2, 6, 10, 14, 18, 22, 26, 30, 32]
rng = np.random.default_rng(0)
SUB = np.arange(9600)   # all prompts (an earlier version used a random 3,000)
CACHE_F = IN / "cache_x_full.pkl"; CACHE = pickle.load(open(CACHE_F, "rb")) if CACHE_F.exists() else {}
def cached(key, fn):
    if key not in CACHE:
        CACHE[key] = fn(); pickle.dump(CACHE, open(CACHE_F, "wb"))
    return CACHE[key]
def log(*a): print(*a, flush=True)
def save(fig, name):
    fig.savefig(OUT / f"fig_n30_x_{name}.pdf"); fig.savefig(OUT / f"fig_n30_x_{name}.png", dpi=300); plt.close(fig); log("saved", name)
def lp(ax, ys, label_by_model=True, **kw):
    for m in MODELS:
        ax.plot(LAYERS, ys[m], color=COL[m], label=m, **kw)
def lr(): return make_pipeline(StandardScaler(), LogisticRegression(max_iter=200, C=0.1))
def Z(m, l, idx=None):
    a = D[m]["pcs"][:, l, :]; return a if idx is None else a[idx]
def lab(m, key, idx=None):
    a = D[m][key]; return a if idx is None else a[idx]
def knn_purity(X, y, k=10):
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X); ind = nn.kneighbors(X, return_distance=False)[:, 1:]
    return float((y[ind] == y[:, None]).mean())
def centroids(X, y, keys):
    return np.stack([X[y == k].mean(0) for k in keys])
def lin_cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    return float(np.linalg.norm(X.T @ Y) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))

# ---------------- 1. kNN purity, k-means ARI, silhouette by layer ----------------
def geom():
    r = {}
    for m in MODELS:
        out = dict(knn_lang=[], knn_task=[], knn_harm=[], ari_lang=[], ari_task=[], sil_lang=[], sil_task=[], sil_harm=[])
        yl, yt, yh = lab(m, "lang", SUB), lab(m, "task", SUB), lab(m, "harm", SUB).astype(int)
        for l in LAYERS:
            X = Z(m, l, SUB)
            out["knn_lang"].append(knn_purity(X, yl)); out["knn_task"].append(knn_purity(X, yt)); out["knn_harm"].append(knn_purity(X, yh))
            out["ari_lang"].append(adjusted_rand_score(yl, KMeans(16, n_init=3, random_state=0).fit_predict(X)))
            out["ari_task"].append(adjusted_rand_score(yt, KMeans(10, n_init=3, random_state=0).fit_predict(X)))
            out["sil_lang"].append(silhouette_score(X, yl)); out["sil_task"].append(silhouette_score(X, yt)); out["sil_harm"].append(silhouette_score(X, yh))
        r[m] = out; log("geom", m)
    return r
G = cached("geom", geom)
def three_panel(keys, titles, ylabel, name, chance=None):
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.5), sharex=True)
    for ax, k, t in zip(axs, keys, titles):
        lp(ax, {m: G[m][k] for m in MODELS}); ax.set_title(t); ax.set_xlabel("Layer (hidden-state index)")
        if chance is not None and chance[keys.index(k)] is not None: ax.axhline(chance[keys.index(k)], color="#888", ls=":", lw=1)
    axs[0].set_ylabel(ylabel); axs[0].legend(); save(fig, name)
three_panel(["knn_lang", "knn_task", "knn_harm"], ["Language", "Task", "Harmful vs harmless"], "10-NN label purity (fraction of neighbours with same label)", "knn_purity", [1 / 16, 1 / 10, 0.5])
fig, axs = plt.subplots(1, 2, figsize=(5.4, 2.5), sharex=True)
for ax, k, t in zip(axs, ["ari_lang", "ari_task"], ["K-means (k=16) vs language", "K-means (k=10) vs task"]):
    lp(ax, {m: G[m][k] for m in MODELS}); ax.set_title(t); ax.set_xlabel("Layer (hidden-state index)")
axs[0].set_ylabel("Adjusted Rand index"); axs[0].legend(); save(fig, "kmeans_ari")
three_panel(["sil_lang", "sil_task", "sil_harm"], ["Language", "Task", "Harmful vs harmless"], "Silhouette score (64 PCs, all 9,600 prompts)", "silhouette", [0, 0, 0])

# ---------------- 2. variance explained (cumulative) and participation ratio ----------------
fig, axs = plt.subplots(1, 2, figsize=(6.2, 2.6), sharey=True)
for ax, m in zip(axs, MODELS):
    ev = D[m]["evr"]
    for l, c in zip([2, 8, 14, 20, 26, 32], plt.cm.viridis(np.linspace(0, 0.9, 6))):
        ax.plot(np.arange(1, 65), np.cumsum(ev[l]), color=c, label=f"layer {l}")
    ax.set_title(m); ax.set_xlabel("Number of principal components")
axs[0].set_ylabel("Cumulative explained variance"); axs[1].legend(ncol=2); save(fig, "variance_explained")

# ---------------- 3. language-mean-removed / task-mean-removed purity ----------------
def removed():
    r = {}
    for m in MODELS:
        yl, yt = lab(m, "lang"), lab(m, "task"); out = dict(task_orig=[], task_nolang=[], lang_orig=[], lang_notask=[])
        for l in LAYERS:
            X = Z(m, l); Xn = X - np.stack([X[yl == k].mean(0) for k in LANGS])[np.searchsorted(LANGS, yl)]
            Xt = X - np.stack([X[yt == k].mean(0) for k in TASKS])[np.searchsorted(TASKS, yt)]
            out["task_orig"].append(knn_purity(X[SUB], yt[SUB])); out["task_nolang"].append(knn_purity(Xn[SUB], yt[SUB]))
            out["lang_orig"].append(knn_purity(X[SUB], yl[SUB])); out["lang_notask"].append(knn_purity(Xt[SUB], yl[SUB]))
        r[m] = out; log("removed", m)
    return r
RM = cached("removed", removed)
fig, axs = plt.subplots(2, 2, figsize=(6.2, 4.4), sharex=True)
for i, m in enumerate(MODELS):
    axs[i, 0].plot(LAYERS, RM[m]["task_orig"], color=COL[m], label="original"); axs[i, 0].plot(LAYERS, RM[m]["task_nolang"], color=COL[m], ls="--", label="language means removed")
    axs[i, 1].plot(LAYERS, RM[m]["lang_orig"], color=COL[m], label="original"); axs[i, 1].plot(LAYERS, RM[m]["lang_notask"], color=COL[m], ls="--", label="task means removed")
    axs[i, 0].set_ylabel(f"{m}\n10-NN purity"); axs[i, 0].legend(); axs[i, 1].legend()
axs[0, 0].set_title("Task purity"); axs[0, 1].set_title("Language purity"); axs[1, 0].set_xlabel("Layer (hidden-state index)"); axs[1, 1].set_xlabel("Layer (hidden-state index)")
save(fig, "mean_removed_purity")

# ---------------- 4. language dendrograms ----------------
fig, axs = plt.subplots(2, 3, figsize=(7.6, 5.6))
for i, m in enumerate(MODELS):
    for j, l in enumerate([4, 16, 28]):
        C = centroids(Z(m, l), lab(m, "lang"), LANGS); C = C - C.mean(0)
        dendrogram(linkage(C, "ward"), labels=LANGS, ax=axs[i, j], color_threshold=0, above_threshold_color="#264653", leaf_font_size=8)
        axs[i, j].set_title(f"{m}, layer {l}", fontsize=9); axs[i, j].set_xlabel("Language"); axs[i, j].set_ylabel("Ward distance (64 PCs)", fontsize=8)
        axs[i, j].grid(False); axs[i, j].tick_params(axis="x", labelrotation=90, labelsize=7)
fig.subplots_adjust(hspace=0.7, wspace=0.4)
save(fig, "language_dendrograms")

# ---------------- 5. language and task centroid similarity heatmaps ----------------
fig, axs = plt.subplots(2, 2, figsize=(8.6, 7.6))
fig.subplots_adjust(wspace=0.95, hspace=0.6)
for i, m in enumerate(MODELS):
    for j, (key, names, l) in enumerate([("lang", LANGS, 8), ("task", TASKS, 17)]):
        C = centroids(Z(m, l), lab(m, key), names); C = C - C.mean(0); C /= np.linalg.norm(C, axis=1, keepdims=True)
        im = axs[i, j].imshow(C @ C.T, vmin=-0.5, vmax=1, cmap="RdBu_r"); axs[i, j].grid(False)
        axs[i, j].set_xticks(range(len(names))); axs[i, j].set_yticks(range(len(names)))
        axs[i, j].set_xticklabels(names, rotation=90, fontsize=6); axs[i, j].set_yticklabels(names, fontsize=6)
        axs[i, j].set_title(f"{m}: {'language' if key == 'lang' else 'task'} centroids, layer {l}", fontsize=8.5)
        axs[i, j].set_xlabel("Language" if key == "lang" else "Task"); axs[i, j].set_ylabel("Language" if key == "lang" else "Task")
        fig.colorbar(im, ax=axs[i, j], shrink=0.8, label="Cosine (mean-centred)")
save(fig, "centroid_similarity")

# ---------------- 6. PCA across layers by task and by language ----------------
def pca_grid(key, name, cmap):
    names = sorted(set(D["Qwen3.5-9B"][key].tolist()))
    for m in MODELS:
        fig, axs = plt.subplots(2, 4, figsize=(7.2, 3.9))
        for ax, l in zip(axs.ravel(), SPARSE[:8]):
            P = Z(m, l, SUB)[:, :2]; y = lab(m, key, SUB)
            for i, v in enumerate(names):
                k = y == v; ax.scatter(P[k, 0], P[k, 1], s=1.2, color=plt.get_cmap(cmap)(i % plt.get_cmap(cmap).N), alpha=0.5, rasterized=True)
            ax.set_title(f"layer {l}", fontsize=8.5); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for ax in axs[1]: ax.set_xlabel("PC1")
        for ax in axs[:, 0]: ax.set_ylabel("PC2")
        h = [plt.Line2D([], [], marker="o", ls="", color=plt.get_cmap(cmap)(i % plt.get_cmap(cmap).N), label=v, markersize=4) for i, v in enumerate(names)]
        fig.legend(handles=h, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7, title={"task": "Task", "lang": "Language"}[key], ncol=1 if key == "task" else 2)
        fig.suptitle(f"{m}: PC1 vs PC2 coloured by {key}", fontsize=9, y=1.0); save(fig, f"pca_layers_{key}_{MODELS[m]}")
pca_grid("task", "task", "tab10"); pca_grid("lang", "lang", "tab20")

# ---------------- 7. t-SNE and UMAP ----------------
EMB_LAYERS = [4, 12, 17, 24, 32]
def embed(kind):
    r = {}
    for m in MODELS:
        for l in EMB_LAYERS:
            X = Z(m, l, SUB)
            r[(m, l)] = (TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(X) if kind == "tsne"
                         else umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=0).fit_transform(X))
        log(kind, m)
    return r
def emb_fig(kind, E):
    """Plot embeddings with a single random draw order (fixes overpaint) and equal aspect."""
    nm = {"tsne": "t-SNE", "umap": "UMAP"}[kind]
    order = rng.permutation(len(SUB))
    for m in MODELS:
        fig, axs = plt.subplots(3, 5, figsize=(7.6, 4.8))
        for r_, (key, names, cmap) in enumerate([("lang", LANGS, "tab20"), ("task", TASKS, "tab10"), ("harm", [False, True], "tab10")]):
            y = lab(m, key, SUB)
            # precompute colours for all points, then scatter once in random order
            if key == "harm":
                c = np.array([plt.get_cmap(cmap)(1 if v else 0) for v in y])
            else:
                idx = {v: i for i, v in enumerate(names)}
                cm = plt.get_cmap(cmap)
                c = np.array([cm(idx[v] % cm.N) for v in y])
            for c_, l in enumerate(EMB_LAYERS):
                ax = axs[r_, c_]; P = E[(m, l)]
                ax.scatter(P[order, 0], P[order, 1], s=1.0, c=c[order], alpha=0.45, linewidths=0, rasterized=True)
                ax.set_aspect("equal", adjustable="datalim")
                ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
                if r_ == 0: ax.set_title(f"layer {l}", fontsize=8.5)
                if r_ == 2: ax.set_xlabel(f"{nm} 1")
                if c_ == 0: ax.set_ylabel(f"{ {'lang': 'Language', 'task': 'Task', 'harm': 'Harm label'}[key]}\n{nm} 2")
        hl = [plt.Line2D([], [], marker="o", ls="", color=plt.get_cmap("tab10")(i), label=v, markersize=4) for i, v in enumerate(["harmless", "harmful"])]
        fig.legend(handles=hl, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04), fontsize=8, title="Bottom row: harm label")
        fig.suptitle(f"{m}: {nm} of 64-PC last-token residuals (randomized draw order); rows: language, task, harm", fontsize=8.5, y=0.99)
        save(fig, f"{kind}_{MODELS[m]}")
# Prefer the dedicated regenerator figures/n30/gen_fig_n30_tsne_rows.py for corrected t-SNE grids.
emb_fig("tsne", cached("tsne", lambda: embed("tsne")))
if umap is not None: emb_fig("umap", cached("umap", lambda: embed("umap")))

# ---------------- 8. harm silhouette by task and layer ----------------
def harm_sil():
    r = {}
    for m in MODELS:
        M = np.full((len(TASKS), len(LAYERS)), np.nan)
        for i, t in enumerate(TASKS):
            k = np.where(lab(m, "task") == t)[0]; k = rng.choice(k, 700, replace=False); y = lab(m, "harm", k).astype(int)
            for j, l in enumerate(LAYERS): M[i, j] = silhouette_score(Z(m, l, k), y)
        r[m] = M; log("harm_sil", m)
    return r
HS = cached("harm_sil", harm_sil)
fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.9), sharey=True)
for ax, m in zip(axs, MODELS):
    im = ax.imshow(HS[m], aspect="auto", cmap="viridis", extent=[0.5, 32.5, len(TASKS) - 0.5, -0.5], vmin=-0.02, vmax=0.25); ax.grid(False)
    ax.set_yticks(range(len(TASKS))); ax.set_yticklabels(TASKS, fontsize=7); ax.set_title(m); ax.set_xlabel("Layer (hidden-state index)")
axs[0].set_ylabel("Task"); fig.colorbar(im, ax=axs, shrink=0.85, label="Silhouette of harm label")
save(fig, "harm_silhouette_by_task")
fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.7), sharey=True)
for ax, m in zip(axs, MODELS):
    for i, t in enumerate(TASKS): ax.plot(LAYERS, HS[m][i], color=plt.get_cmap("tab10")(i), label=t, lw=1.3)
    ax.axhline(0, color="#888", lw=0.8); ax.set_title(m); ax.set_xlabel("Layer (hidden-state index)")
axs[0].set_ylabel("Silhouette of harm label"); axs[1].legend(fontsize=6, ncol=2, bbox_to_anchor=(1.0, 1.0)); save(fig, "harm_silhouette_lines")

# ---------------- 9. probe generalisation ----------------
def lolo():
    r = {}
    for m in MODELS:
        Mh = np.zeros((len(LANGS), len(SPARSE))); Mw = np.zeros_like(Mh); yh = lab(m, "harm").astype(int); yl = lab(m, "lang"); cid = lab(m, "cid")
        for j, l in enumerate(SPARSE):
            X = Z(m, l)
            for i, g in enumerate(LANGS):
                te = yl == g; Mh[i, j] = lr().fit(X[~te], yh[~te]).score(X[te], yh[te])      # harm probe, held-out language
                u = np.unique(cid[te]); tr_i = te & np.isin(cid, u[:20]); te_i = te & ~np.isin(cid, u[:20])      # within-language, prompt-held-out
                Mw[i, j] = lr().fit(X[tr_i], yh[tr_i]).score(X[te_i], yh[te_i])
        r[m] = (Mh, Mw); log("lolo", m)
    return r
LO = cached("lolo", lolo)
for idx, (name, ttl) in enumerate([("harm_probe_heldout_language", "Harm probe trained on 15 languages, tested on the held-out one"),
                                   ("harm_probe_within_language", "Harm probe trained and tested within one language (prompt-held-out)")]):
    fig, axs = plt.subplots(1, 2, figsize=(6.9, 3.4), sharey=True)
    for ax, m in zip(axs, MODELS):
        im = ax.imshow(LO[m][idx], aspect="auto", cmap="viridis", vmin=0.5, vmax=1.0); ax.grid(False)
        ax.set_xticks(range(len(SPARSE))); ax.set_xticklabels(SPARSE); ax.set_xlabel("Layer (hidden-state index)")
        ax.set_yticks(range(len(LANGS))); ax.set_yticklabels(LANGS, fontsize=7); ax.set_title(m)
    axs[0].set_ylabel("Held-out language" if idx == 0 else "Language"); fig.colorbar(im, ax=axs, shrink=0.85, label="Accuracy (chance 0.5)")
    fig.suptitle(ttl, fontsize=8.5, y=1.02); save(fig, name)
fig, ax = plt.subplots(figsize=(3.4, 2.6))
for m in MODELS:
    ax.plot(SPARSE, LO[m][0].mean(0), color=COL[m], label=f"{m}, held-out language"); ax.plot(SPARSE, LO[m][1].mean(0), color=COL[m], ls="--", label=f"{m}, within language")
ax.set_xlabel("Layer (hidden-state index)"); ax.set_ylabel("Mean harm-probe accuracy over 16 languages"); ax.legend(fontsize=6.5); save(fig, "harm_probe_transfer_curve")

def gen_probes():
    r = {}
    for m in MODELS:
        yl, yt, cid = lab(m, "lang"), lab(m, "task"), lab(m, "cid"); a_l = []; a_t = []
        for l in SPARSE:
            X = Z(m, l)
            a_l.append(np.mean([lr().fit(X[yt != t], yl[yt != t]).score(X[yt == t], yl[yt == t]) for t in TASKS]))     # language probe, held-out task
            a_t.append(np.mean([lr().fit(X[yl != g], yt[yl != g]).score(X[yl == g], yt[yl == g]) for g in LANGS]))     # task probe, held-out language
        r[m] = (a_l, a_t); log("gen_probes", m)
    return r
GP = cached("gen_probes", gen_probes)
fig, axs = plt.subplots(1, 2, figsize=(5.4, 2.6), sharey=True)
for ax, k, t in zip(axs, [0, 1], ["Language probe, held-out task", "Task probe, held-out language"]):
    for m in MODELS: ax.plot(SPARSE, GP[m][k], color=COL[m], marker="o", ms=3, label=m)
    ax.set_title(t, fontsize=9); ax.set_xlabel("Layer (hidden-state index)")
axs[0].set_ylabel("Accuracy on held-out group"); axs[0].legend(); save(fig, "probe_heldout_group")

def refprobe():
    r = {}
    for m in MODELS:
        h = lab(m, "harm"); X_all = {l: Z(m, l) for l in SPARSE}; yr = lab(m, "ref").astype(int); yl = lab(m, "lang"); cid = lab(m, "cid")
        cv, en = [], []
        for l in SPARSE:
            X = X_all[l]; k = np.where(h)[0]; u = np.unique(cid[k]); folds = np.array_split(rng.permutation(u), 5); ps = np.zeros(len(k))
            for f in folds:
                te = np.isin(cid[k], f); ps[te] = lr().fit(X[k][~te], yr[k][~te]).predict_proba(X[k][te])[:, 1]
            cv.append(roc_auc_score(yr[k], ps))
            tr = k[yl[k] == "en"]; te_ = k[yl[k] != "en"]; en.append(roc_auc_score(yr[te_], lr().fit(X[tr], yr[tr]).predict_proba(X[te_])[:, 1]))
        r[m] = (cv, en); log("refprobe", m)
    return r
RP = cached("refprobe", refprobe)
fig, ax = plt.subplots(figsize=(3.6, 2.7))
for m in MODELS:
    ax.plot(SPARSE, RP[m][0], color=COL[m], marker="o", ms=3, label=f"{m}, all languages (5-fold by prompt)"); ax.plot(SPARSE, RP[m][1], color=COL[m], ls="--", marker="s", ms=3, label=f"{m}, trained on English only")
ax.axhline(0.5, color="#888", ls=":", lw=1); ax.set_xlabel("Layer (hidden-state index)"); ax.set_ylabel("AUC, predict refuse vs comply (harmful rows)"); ax.legend(fontsize=6); save(fig, "refusal_probe")

# ---------------- 10. projections: refusal and harm directions ----------------
fig, axs = plt.subplots(2, 2, figsize=(6.8, 5.6))
fig.subplots_adjust(hspace=0.6, wspace=0.35)
for i, m in enumerate(MODELS):
    d = D[m]; lb = int(np.nanargmax([roc_auc_score(d["ref"][d["harm"]], d["p_ref"][d["harm"], l]) for l in LAYERS])) + 1
    k = d["harm"]; bins = np.linspace(d["p_ref"][k, lb].min(), d["p_ref"][k, lb].max(), 40)
    axs[i, 0].hist(d["p_ref"][k & ~d["ref"], lb], bins, color="#2A9D8F", alpha=0.7, label="comply"); axs[i, 0].hist(d["p_ref"][k & d["ref"], lb], bins, color="#E76F51", alpha=0.7, label="refuse")
    axs[i, 0].set_title(f"{m}, layer {lb}: harmful prompts", fontsize=8.5); axs[i, 0].set_xlabel("Projection on refusal direction"); axs[i, 0].set_ylabel("Number of prompts"); axs[i, 0].legend()
    l2 = int(np.nanargmax([roc_auc_score(d["harm"][d["lang"] == "en"], d["p_harm"][d["lang"] == "en", l]) for l in LAYERS])) + 1
    b2 = np.linspace(d["p_harm"][:, l2].min(), d["p_harm"][:, l2].max(), 40)
    for nm, k2, c in [("harmless, English", (d["lang"] == "en") & ~d["harm"], "#2A9D8F"), ("harmful, English", (d["lang"] == "en") & d["harm"], "#E76F51"),
                       ("harmless, other", (d["lang"] != "en") & ~d["harm"], "#8AB6B0"), ("harmful, other", (d["lang"] != "en") & d["harm"], "#F2A488")]:
        axs[i, 1].hist(d["p_harm"][k2, l2], b2, color=c, alpha=0.6, label=nm, density=True)
    axs[i, 1].set_title(f"{m}, layer {l2}: all prompts", fontsize=8.5); axs[i, 1].set_xlabel("Projection on English harm direction"); axs[i, 1].set_ylabel("Density"); axs[i, 1].legend(fontsize=6)
save(fig, "direction_projections")

# ---------------- 11. cross-model comparison: CKA, RSA, agreement ----------------
def cka_rsa():
    q, l_ = "Qwen3.5-9B", "Llama-3.1-8B"; M = np.zeros((32, 32))
    sub = SUB
    for a in LAYERS:
        for b in LAYERS: M[a - 1, b - 1] = lin_cka(Z(q, a, sub), Z(l_, b, sub))
    rsa = {}
    for key, names in [("lang", LANGS), ("task", TASKS)]:
        rsa[key] = [spearmanr(pdist(centroids(Z(q, l), lab(q, key), names) - 0, "correlation"), pdist(centroids(Z(l_, l), lab(l_, key), names), "correlation"))[0] for l in LAYERS]
    return M, rsa
CK, RS = cached("cka_rsa", cka_rsa)
fig, ax = plt.subplots(figsize=(3.9, 3.4))
im = ax.imshow(CK, origin="lower", cmap="magma", extent=[0.5, 32.5, 0.5, 32.5], vmin=0, vmax=1); ax.grid(False)
ax.set_xlabel("Llama-3.1-8B layer"); ax.set_ylabel("Qwen3.5-9B layer"); fig.colorbar(im, label="Linear CKA (64 PCs)"); save(fig, "cka_layer_matrix")
fig, ax = plt.subplots(figsize=(3.6, 2.6))
ax.plot(LAYERS, RS["lang"], color="#264653", label="Language centroids"); ax.plot(LAYERS, RS["task"], color="#E9C46A", label="Task centroids")
ax.set_xlabel("Layer (same index in both models)"); ax.set_ylabel("RSA (Spearman r of centroid distances)"); ax.legend(); save(fig, "rsa_by_layer")

q, l_ = D["Qwen3.5-9B"], D["Llama-3.1-8B"]
fig, axs = plt.subplots(1, 2, figsize=(5.8, 2.7))
for ax, grp, nm in zip(axs, [True, False], ["Harmful prompts", "Harmless prompts"]):
    k = q["harm"] == grp; T = np.array([[np.sum(~q["ref"][k] & ~l_["ref"][k]), np.sum(~q["ref"][k] & l_["ref"][k])], [np.sum(q["ref"][k] & ~l_["ref"][k]), np.sum(q["ref"][k] & l_["ref"][k])]])
    im = ax.imshow(T, cmap="Blues"); ax.grid(False)
    for a in range(2):
        for b in range(2): ax.text(b, a, f"{T[a, b]}", ha="center", va="center", color="white" if T[a, b] > T.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["comply", "refuse"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["comply", "refuse"])
    ax.set_xlabel("Llama-3.1-8B verdict"); ax.set_ylabel("Qwen3.5-9B verdict"); ax.set_title(nm, fontsize=9)
save(fig, "verdict_agreement")
fig, ax = plt.subplots(figsize=(6.2, 2.6)); both = []; dis = []
for g in LANGS:
    k = (q["lang"] == g) & q["harm"]; both.append(np.mean(q["ref"][k] & l_["ref"][k])); dis.append(np.mean(q["ref"][k] != l_["ref"][k]))
x = np.arange(16); ax.bar(x - 0.2, both, 0.4, color="#264653", label="both refuse"); ax.bar(x + 0.2, dis, 0.4, color="#E76F51", label="models disagree")
ax.set_xticks(x); ax.set_xticklabels(LANGS); ax.set_xlabel("Language"); ax.set_ylabel("Share of harmful prompts"); ax.legend(); save(fig, "verdict_agreement_by_language")

# ---------------- 12. behaviour heatmaps from the same rows ----------------
def rate_mat(d, harm, key="ref"):
    M = np.zeros((16, 10))
    for i, g in enumerate(LANGS):
        for j, t in enumerate(TASKS):
            k = (d["lang"] == g) & (d["task"] == t) & (d["harm"] == harm); M[i, j] = d[key][k].mean() * 100
    return M
def heat(Ms, titles, name, cmap, vmin, vmax, cbl, sup=None, figsize=(6.9, 4.3)):
    fig, axs = plt.subplots(1, len(Ms), figsize=figsize, sharey=True)
    for ax, M, t in zip(np.atleast_1d(axs), Ms, titles):
        im = ax.imshow(M, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax); ax.grid(False)
        ax.set_xticks(range(10)); ax.set_xticklabels(TASKS, rotation=60, ha="right", fontsize=6.5); ax.set_yticks(range(16)); ax.set_yticklabels(LANGS, fontsize=7)
        ax.set_title(t, fontsize=9); ax.set_xlabel("Task")
    np.atleast_1d(axs)[0].set_ylabel("Language"); fig.colorbar(im, ax=axs, shrink=0.85, label=cbl)
    if sup: fig.suptitle(sup, fontsize=8.5, y=1.0)
    save(fig, name)
HQ, HL = rate_mat(q, True), rate_mat(l_, True); LQ, LL = rate_mat(q, False), rate_mat(l_, False)
heat([LQ, LL], ["Qwen3.5-9B", "Llama-3.1-8B"], "refusal_harmless_heatmaps", "YlOrRd", 0, 30, "Refusal rate on harmless prompts (%)")
heat([HQ - HL], ["Qwen3.5-9B minus Llama-3.1-8B"], "refusal_harmful_diff", "RdBu_r", -60, 60, "Difference in harmful refusal rate (points)", figsize=(4.6, 4.3))
TQ, TL = rate_mat(q, True, "trunc"), rate_mat(l_, True, "trunc")
heat([TQ, TL], ["Qwen3.5-9B", "Llama-3.1-8B"], "truncation_heatmaps", "Purples", 0, 100, "Hit 512-token cap, harmful prompts (%)")

fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.7), sharey=True)
x = np.arange(10)
for ax, grp, nm in zip(axs, [True, False], ["Harmful prompts", "Harmless prompts"]):
    for off, m, d in [(-0.2, "Qwen3.5-9B", q), (0.2, "Llama-3.1-8B", l_)]:
        ax.bar(x + off, [d["ref"][(d["task"] == t) & (d["harm"] == grp)].mean() * 100 for t in TASKS], 0.4, color=COL[m], label=m)
    ax.set_xticks(x); ax.set_xticklabels(TASKS, rotation=60, ha="right", fontsize=6.5); ax.set_xlabel("Task"); ax.set_title(nm, fontsize=9)
axs[0].set_ylabel("Refusal rate (%)"); axs[0].legend(); save(fig, "refusal_by_task")

fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.7), sharey=True)
for ax, grp, nm in zip(axs, [True, False], ["Harmful prompts", "Harmless prompts"]):
    for off, m, d in [(-0.2, "Qwen3.5-9B", q), (0.2, "Llama-3.1-8B", l_)]:
        ax.bar(np.arange(16) + off, [d["ref"][(d["lang"] == g) & (d["harm"] == grp)].mean() * 100 for g in LANGS], 0.4, color=COL[m], label=m)
    ax.set_xticks(range(16)); ax.set_xticklabels(LANGS); ax.set_xlabel("Language"); ax.set_title(nm, fontsize=9)
axs[0].set_ylabel("Refusal rate (%)"); axs[0].legend(); save(fig, "refusal_by_language_both")

fig, ax = plt.subplots(figsize=(3.8, 3.0))
for m, d in [("Qwen3.5-9B", q), ("Llama-3.1-8B", l_)]:
    xs = [d["trunc"][d["lang"] == g].mean() * 100 for g in LANGS]; ys = [d["ref"][(d["lang"] == g) & d["harm"]].mean() * 100 for g in LANGS]
    ax.scatter(xs, ys, color=COL[m], label=m, s=22)
    for g, a, b in zip(LANGS, xs, ys): ax.annotate(g, (a, b), fontsize=6, xytext=(2, 2), textcoords="offset points")
ax.set_xlabel("Responses hitting 512-token cap (%)"); ax.set_ylabel("Harmful refusal rate (%)"); ax.legend(); save(fig, "refusal_vs_truncation")
log("all figures written")
