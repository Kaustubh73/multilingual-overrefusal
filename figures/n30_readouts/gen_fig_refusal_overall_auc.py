#!/usr/bin/env python3
"""Fig: overall AUC of the EN-fitted refusal direction (R1 summary scorecard).

Four readouts per model, horizontal grouped bars:
  1. EN bare prompts (the 60-row fit cell, in-sample)
  2. EN, all 10 tasks pooled (held-out rows)
  3. Overall: mean AUC over the 16 languages (each language pools its 10 tasks)
  4. Overall: mean AUC over the 10 tasks (each task pools its 16 languages)
Worst language annotated in the caption text.
"""
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results" / "n30_readouts"
OUT = Path(__file__).resolve().parent

BEST = {"llama": 20, "qwen": 29}
C_LLAMA, C_QWEN = "#E76F51", "#2A9D8F"
MODEL_NAME = {"llama": "Llama-3.1-8B", "qwen": "Qwen3.5-9B"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.labelsize": 10, "legend.fontsize": 9, "legend.frameon": False,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.15,
})

stats = {}
for model in BEST:
    langs, tasks = {}, {}
    for r in csv.DictReader(open(SRC / model / "r1_auc_by_lang.csv")):
        if int(r["layer"]) == BEST[model]:
            langs[r["lang"]] = float(r["auc"])
    for r in csv.DictReader(open(SRC / model / "r1_auc_by_task.csv")):
        if int(r["layer"]) == BEST[model]:
            tasks[r["task"]] = float(r["auc"])
    # EN fit cell (in-sample)
    rows = [r for r in csv.DictReader(open(SRC / model / "r1_proj_en_notask_best.csv"))
            if int(r["layer"]) == BEST[model]]
    ref = np.array([float(r["proj"]) for r in rows if r["verdict"] == "refuse"])
    com = np.array([float(r["proj"]) for r in rows if r["verdict"] == "comply"])
    allv = np.concatenate([ref, com])
    rk = allv.argsort().argsort()
    fit_auc = (rk[:len(ref)].sum() - len(ref) * (len(ref) - 1) / 2) / (len(ref) * len(com))
    worst = min(langs, key=langs.get)
    stats[model] = {
        "fit": float(fit_auc), "en_all": langs["en"],
        "mean_lang": float(np.mean(list(langs.values()))),
        "mean_task": float(np.mean(list(tasks.values()))),
        "worst": (worst, langs[worst]),
    }

rows_labels = ["EN bare prompts\n(fit cell, in-sample)",
               "EN, all 10 tasks\n(held-out rows)",
               "OVERALL\nmean of 16 languages",
               "OVERALL\nmean of 10 tasks"]
fig, ax = plt.subplots(figsize=(6.8, 4.0))
y = np.arange(len(rows_labels))
h = 0.34
keys = ["fit", "en_all", "mean_lang", "mean_task"]
ax.barh(y + h / 2 + 0.02, [stats["llama"][k] for k in keys], h,
        color=C_LLAMA, label="Llama-3.1-8B (L20)", edgecolor="white", linewidth=0.4)
ax.barh(y - h / 2 - 0.02, [stats["qwen"][k] for k in keys], h,
        color=C_QWEN, label="Qwen3.5-9B (L29)", edgecolor="white", linewidth=0.4)
for yy, k in zip(y + h / 2 + 0.02, keys):
    ax.text(stats["llama"][k] - 0.008, yy, f"{stats['llama'][k]:.2f}", ha="right",
            va="center", fontsize=8.5, color="white", fontweight="bold")
for yy, k in zip(y - h / 2 - 0.02, keys):
    ax.text(stats["qwen"][k] - 0.008, yy, f"{stats['qwen'][k]:.2f}", ha="right",
            va="center", fontsize=8.5, color="white", fontweight="bold")
ax.axvline(0.5, color="#777", lw=0.9, ls="--")
ax.text(0.505, len(rows_labels) - 0.42, "chance", fontsize=8, color="#777")
ax.set_yticks(y)
ax.set_yticklabels(rows_labels, fontsize=9)
ax.invert_yaxis()
ax.set_xlim(0.4, 1.02)
ax.set_xlabel("AUC of the refusal direction")
ax.set_title("How well does the one English direction read the whole grid?", loc="left")
ax.legend(loc="lower right")
fig.text(0.01, -0.05,
         f"Worst language: Llama lo = {stats['llama']['worst'][1]:.2f}, "
         f"Qwen yo = {stats['qwen']['worst'][1]:.2f}.  "
         "Each language AUC pools its 300 rows (10 tasks); each task AUC pools 480 rows (16 languages).",
         fontsize=7.5, color="#555")
fig.savefig(OUT / "fig_refusal_overall_auc.png")
fig.savefig(OUT / "fig_refusal_overall_auc.pdf")
print("wrote", OUT / "fig_refusal_overall_auc.png")
for m in stats:
    print(m, {k: round(v, 3) if isinstance(v, float) else v for k, v in stats[m].items()})
