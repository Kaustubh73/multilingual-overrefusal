#!/usr/bin/env python3
"""Figure pack for Experiment 10 readouts. Reads results/n30_readouts/<model>/ CSVs.

  python scripts/x/plot_n30_readouts.py --indir results/n30_readouts/qwen --outdir figures/n30_readouts/qwen
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

# Okabe-Ito
OI = {
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "pink": "#CC79A7",
    "black": "#000000",
}
FAMILY_COLOR = {"bare": OI["vermillion"], "open": OI["blue"], "closed": OI["green"]}
HIGHLIGHT_TASKS = {"pos_tagging", "character_counting"}


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        v = float(x)
        return v if v == v else np.nan
    except (TypeError, ValueError):
        return np.nan


def setup_mpl():
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 140,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    })
    return plt


def save(fig, out: Path, stem: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.png")
    fig.savefig(out / f"{stem}.pdf")
    print("wrote", stem, flush=True)


def heatmap_pivot(plt, rows, row_key, col_key, val_key, title, out, stem, cmap="viridis"):
    if not rows:
        return
    rlabs = sorted({r[row_key] for r in rows}, key=lambda x: (fnum(x) if str(x).replace(".", "").isdigit() else x))
    # layers as int sort if row_key is layer... we put layer on x
    # convention: col = layer, row = lang/task
    layers = sorted({int(float(r["layer"])) for r in rows})
    cats = sorted({r[row_key] for r in rows})
    M = np.full((len(cats), len(layers)), np.nan)
    ci = {c: i for i, c in enumerate(cats)}
    li = {l: i for i, l in enumerate(layers)}
    for r in rows:
        M[ci[r[row_key]], li[int(float(r["layer"]))]] = fnum(r[val_key])
    fig, ax = plt.subplots(figsize=(10, max(3.5, 0.28 * len(cats))))
    im = ax.imshow(M, aspect="auto", cmap=cmap, interpolation="nearest", vmin=0 if val_key == "auc" else None,
                   vmax=1 if val_key == "auc" else None)
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels(cats, fontsize=8)
    step = max(1, len(layers) // 16)
    ax.set_xticks(range(0, len(layers), step))
    ax.set_xticklabels([layers[i] for i in range(0, len(layers), step)], fontsize=8)
    ax.set_xlabel("layer")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    save(fig, out, stem)
    plt.close(fig)


def plot_family_lines(plt, rows, out, stem):
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    for fam in ("bare", "open", "closed"):
        pts = sorted([r for r in rows if r["family"] == fam], key=lambda r: int(float(r["layer"])))
        if not pts:
            continue
        ax.plot([int(float(r["layer"])) for r in pts], [fnum(r["auc"]) for r in pts],
                label=fam, color=FAMILY_COLOR[fam], lw=2)
    ax.set_xlabel("layer")
    ax.set_ylabel("AUC (refusal projection)")
    ax.set_ylim(0.4, 1.02)
    ax.legend(frameon=False)
    ax.set_title("R1: refusal-direction AUC by task family")
    save(fig, out, stem)
    plt.close(fig)


def plot_cos_bar(plt, rows, best_layer, out, stem):
    pts = [r for r in rows if int(float(r["layer"])) == best_layer]
    if not pts:
        return
    pts = sorted(pts, key=lambda r: fnum(r["cos_to_en_nt"]))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = [OI["vermillion"] if r["task"] in HIGHLIGHT_TASKS else FAMILY_COLOR.get(r["family"], OI["blue"])
              for r in pts]
    ax.barh([r["task"] for r in pts], [fnum(r["cos_to_en_nt"]) for r in pts], color=colors)
    ax.set_xlabel(f"cosine to EN refusal dir (layer {best_layer})")
    ax.set_title("R2: task refusal dirs vs EN fit (POS/char highlighted)")
    ax.axvline(0, color="k", lw=0.8)
    save(fig, out, stem)
    plt.close(fig)


def plot_cos_lines(plt, rows, out, stem):
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    tasks = sorted({r["task"] for r in rows})
    for t in tasks:
        pts = sorted([r for r in rows if r["task"] == t], key=lambda r: int(float(r["layer"])))
        lw = 2.5 if t in HIGHLIGHT_TASKS else 1.0
        alpha = 1.0 if t in HIGHLIGHT_TASKS else 0.45
        ax.plot([int(float(r["layer"])) for r in pts], [fnum(r["cos_to_en_nt"]) for r in pts],
                label=t if t in HIGHLIGHT_TASKS else None, lw=lw, alpha=alpha,
                color=OI["vermillion"] if t in HIGHLIGHT_TASKS else FAMILY_COLOR.get(pts[0]["family"], OI["sky"]))
    ax.set_xlabel("layer")
    ax.set_ylabel("cosine to EN refusal dir")
    ax.set_title("R2: cosine(task_dir, EN_dir) vs layer")
    ax.legend(frameon=False, title="highlight")
    save(fig, out, stem)
    plt.close(fig)


def plot_cosine_matrix(plt, npz_path: Path, kind: str, best_layer: int, out, stem):
    if not npz_path.exists():
        return
    z = np.load(npz_path)
    key = "cos_task" if kind == "task" else "cos_lang"
    labels = list(z["tasks" if kind == "task" else "langs"])
    M = z[key][best_layer]
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(M, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_title(f"R2: {kind} refusal-dir cosines (layer {best_layer})")
    fig.colorbar(im, ax=ax, fraction=0.046)
    save(fig, out, stem)
    plt.close(fig)


def plot_violin(plt, path: Path, out, stem):
    rows = read_csv(path)
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for verdict, color in (("refuse", OI["vermillion"]), ("comply", OI["green"])):
        vals = [fnum(r["proj"]) for r in rows if r["verdict"] == verdict]
        if not vals:
            continue
        parts = ax.violinplot(vals, positions=[0 if verdict == "refuse" else 1], showmeans=True, showextrema=False)
        for b in parts["bodies"]:
            b.set_facecolor(color)
            b.set_alpha(0.7)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["refuse", "comply"])
    layer = rows[0].get("layer", "?")
    ax.set_ylabel("projection on EN refusal dir")
    ax.set_title(f"R1: EN projections at best layer {layer}")
    save(fig, out, stem)
    plt.close(fig)


def plot_r3_acc(plt, rows, out, stem):
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    for span, color in (("instr", OI["blue"]), ("content", OI["orange"]), ("last", OI["green"])):
        pts = sorted([r for r in rows if r["span"] == span], key=lambda r: int(float(r["layer"])))
        if not pts:
            continue
        ax.plot([int(float(r["layer"])) for r in pts], [fnum(r["accuracy"]) for r in pts],
                label=span, color=color, lw=2)
    ax.set_xlabel("layer")
    ax.set_ylabel("task probe accuracy")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    ax.set_title("R3: task probe — instruction vs content vs last token")
    save(fig, out, stem)
    plt.close(fig)


def plot_r3_delta(plt, rows, out, stem):
    if not rows:
        return
    rows = sorted(rows, key=lambda r: fnum(r["delta"]))
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.barh([r["lang"] for r in rows], [fnum(r["delta"]) for r in rows], color=OI["blue"])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("acc(instr) − acc(content)")
    ax.set_title("R3: instruction − content task-probe gap by language")
    save(fig, out, stem)
    plt.close(fig)


def plot_r3_confusion(plt, npz_path: Path, out, stem):
    if not npz_path.exists():
        return
    z = np.load(npz_path)
    M = z["matrix"].astype(np.float64)
    tasks = list(z["tasks"])
    # row-normalize
    rs = M.sum(1, keepdims=True).clip(min=1)
    Mn = M / rs
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(Mn, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(tasks)))
    ax.set_yticks(range(len(tasks)))
    ax.set_xticklabels(tasks, rotation=90, fontsize=7)
    ax.set_yticklabels(tasks, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"R3 confusion ({stem})")
    fig.colorbar(im, ax=ax, fraction=0.046)
    save(fig, out, stem)
    plt.close(fig)


def plot_wendler(plt, rows, out, stem, filter_prefix=None):
    if not rows:
        return
    if filter_prefix:
        rows = [r for r in rows if r["lang"].startswith(filter_prefix)]
    else:
        rows = [r for r in rows if not r["lang"].startswith("family:")]
    langs = sorted({r["lang"] for r in rows})
    n = len(langs)
    if n == 0:
        return
    ncols = 4
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 2.4 * nrows), sharex=True, sharey=True)
    axes = np.array(axes).reshape(-1)
    for i, g in enumerate(langs):
        ax = axes[i]
        pts = sorted([r for r in rows if r["lang"] == g], key=lambda r: int(float(r["layer"])))
        ax.plot([int(float(r["layer"])) for r in pts], [fnum(r["p_input"]) for r in pts],
                color=OI["blue"], label="P(input)", lw=1.8)
        ax.plot([int(float(r["layer"])) for r in pts], [fnum(r["p_en"]) for r in pts],
                color=OI["orange"], label="P(EN)", lw=1.8)
        ax.set_title(g, fontsize=9)
        if i == 0:
            ax.legend(frameon=False, fontsize=7)
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")
    fig.suptitle("R4: Wendler-style language mass vs layer", y=1.01)
    fig.supxlabel("layer")
    fig.supylabel("relative lang-token mass")
    save(fig, out, stem)
    plt.close(fig)


def plot_entropy(plt, rows, out, stem):
    rows = [r for r in rows if not r["lang"].startswith("family:")]
    if not rows:
        return
    langs = sorted({r["lang"] for r in rows})
    layers = sorted({int(float(r["layer"])) for r in rows})
    M = np.full((len(langs), len(layers)), np.nan)
    li = {l: i for i, l in enumerate(layers)}
    gi = {g: i for i, g in enumerate(langs)}
    for r in rows:
        M[gi[r["lang"]], li[int(float(r["layer"]))]] = fnum(r["entropy"])
    fig, ax = plt.subplots(figsize=(10, 4.5))
    im = ax.imshow(M, aspect="auto", cmap="magma")
    ax.set_yticks(range(len(langs)))
    ax.set_yticklabels(langs, fontsize=8)
    step = max(1, len(layers) // 16)
    ax.set_xticks(range(0, len(layers), step))
    ax.set_xticklabels([layers[i] for i in range(0, len(layers), step)], fontsize=8)
    ax.set_xlabel("layer")
    ax.set_title("R4: next-token entropy over language-token union")
    fig.colorbar(im, ax=ax, fraction=0.02)
    save(fig, out, stem)
    plt.close(fig)


def plot_crossover(plt, rows, out, stem):
    if not rows:
        return
    # resource tiers (rough): high / mid / low
    HIGH = {"en", "es", "pt", "zh", "ja"}
    MID = {"ar", "hi", "id", "tr", "th"}
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for r in rows:
        g = r["lang"]
        if not r["crossover_layer"]:
            continue
        color = OI["green"] if g in HIGH else (OI["blue"] if g in MID else OI["orange"])
        ax.scatter(fnum(r["crossover_layer"]), g, color=color, s=60, zorder=3)
    ax.set_xlabel("crossover layer (P(input) > P(EN))")
    ax.set_title("R4: late-layer return crossover by language")
    save(fig, out, stem)
    plt.close(fig)


def plot_scorecard(plt, indir: Path, out, stem):
    """One-panel headline numbers."""
    s12 = json.loads((indir / "r1_r2_summary.json").read_text()) if (indir / "r1_r2_summary.json").exists() else {}
    s3 = json.loads((indir / "r3_summary.json").read_text()) if (indir / "r3_summary.json").exists() else {}
    cos = read_csv(indir / "r2_cos_to_en_nt.csv")
    bl = int(s12.get("best_layer", 0))
    pos = next((fnum(r["cos_to_en_nt"]) for r in cos if int(float(r["layer"])) == bl and r["task"] == "pos_tagging"), np.nan)
    ch = next((fnum(r["cos_to_en_nt"]) for r in cos if int(float(r["layer"])) == bl and r["task"] == "character_counting"), np.nan)
    cross = read_csv(indir / "r4_crossover_by_lang.csv")
    cross_med = np.nanmedian([fnum(r["crossover_layer"]) for r in cross if r["crossover_layer"]])

    labels = [
        f"R1 best-layer AUC\n{s12.get('best_layer_auc_harmful', float('nan')):.3f}",
        f"R2 POS cos\n{pos:.2f}",
        f"R2 char-count cos\n{ch:.2f}",
        f"R3 instr−content\n{(s3.get('peak_instr', {}).get('acc', np.nan) or np.nan) - (s3.get('peak_content', {}).get('acc', np.nan) or np.nan):.2f}",
        f"R4 crossover med\n{cross_med:.0f}",
    ]
    vals = [
        s12.get("best_layer_auc_harmful", 0) or 0,
        abs(pos) if pos == pos else 0,
        abs(ch) if ch == ch else 0,
        abs((s3.get("peak_instr", {}).get("acc", 0) or 0) - (s3.get("peak_content", {}).get("acc", 0) or 0)),
        (cross_med / 40) if cross_med == cross_med else 0,
    ]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.bar(range(len(labels)), vals, color=[OI["blue"], OI["vermillion"], OI["vermillion"], OI["sky"], OI["green"]])
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("headline (mixed units)")
    ax.set_title(f"Experiment 10 scorecard (fit={s12.get('fit_scope', '?')})")
    save(fig, out, stem)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", required=True)
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()
    indir, out = Path(a.indir), Path(a.outdir)
    plt = setup_mpl()

    summary = {}
    if (indir / "r1_r2_summary.json").exists():
        summary = json.loads((indir / "r1_r2_summary.json").read_text())
    best = int(summary.get("best_layer", 16))

    heatmap_pivot(plt, read_csv(indir / "r1_auc_by_lang.csv"), "lang", "layer", "auc",
                  "R1: AUC by language", out, "fig01_r1_auc_lang")
    heatmap_pivot(plt, read_csv(indir / "r1_d_by_lang.csv"), "lang", "layer", "cohens_d",
                  "R1: Cohen's d by language", out, "fig02_r1_d_lang", cmap="coolwarm")
    heatmap_pivot(plt, read_csv(indir / "r1_auc_by_task.csv"), "task", "layer", "auc",
                  "R1: AUC by task", out, "fig03_r1_auc_task")
    heatmap_pivot(plt, read_csv(indir / "r1_d_by_task.csv"), "task", "layer", "cohens_d",
                  "R1: Cohen's d by task", out, "fig04_r1_d_task", cmap="coolwarm")
    plot_family_lines(plt, read_csv(indir / "r1_auc_by_family.csv"), out, "fig05_r1_family_auc")
    for cand in ("r1_proj_en_notask_best.csv", "r1_proj_en_harmful_best.csv"):
        if (indir / cand).exists():
            plot_violin(plt, indir / cand, out, "fig06_r1_violin")
            break

    plot_cosine_matrix(plt, indir / "r2_cosines.npz", "task", best, out, "fig07_r2_cos_task")
    plot_cosine_matrix(plt, indir / "r2_cosines.npz", "lang", best, out, "fig08_r2_cos_lang")
    plot_cos_bar(plt, read_csv(indir / "r2_cos_to_en_nt.csv"), best, out, "fig09_r2_cos_bar")
    plot_cos_lines(plt, read_csv(indir / "r2_cos_to_en_nt.csv"), out, "fig10_r2_cos_lines")

    plot_r3_acc(plt, read_csv(indir / "r3_task_probe_accuracy.csv"), out, "fig11_r3_probe_acc")
    for p in sorted(indir.glob("r3_confusion_*.npz")):
        plot_r3_confusion(plt, p, out, f"fig12_{p.stem}")
    plot_r3_delta(plt, read_csv(indir / "r3_delta_by_lang.csv"), out, "fig13_r3_delta_lang")

    wrows = read_csv(indir / "r4_wendler_curves.csv")
    plot_wendler(plt, wrows, out, "fig14_r4_wendler_by_lang")
    plot_wendler(plt, wrows, out, "fig15_r4_wendler_by_family", filter_prefix="family:")
    plot_entropy(plt, wrows, out, "fig16_r4_entropy")
    plot_crossover(plt, read_csv(indir / "r4_crossover_by_lang.csv"), out, "fig17_r4_crossover")
    plot_scorecard(plt, indir, out, "fig19_scorecard")
    print("done figures ->", out)


if __name__ == "__main__":
    main()
