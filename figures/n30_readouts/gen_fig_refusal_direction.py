#!/usr/bin/env python3
"""Figs: refusal-direction slides (R1/R2), publication-styled, one figure per file.

  fig_refusal_violin_both.png   EN no_task projections at best layer (2 panels)
  fig_refusal_auc_lang_both.png AUC by language at best layer, both models
  fig_refusal_cos_lang.png      per-language direction cosine to EN, both models
  fig_refusal_cos_task.png      per-task direction cosine to EN, both models
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results" / "n30_readouts"
OUT = Path(__file__).resolve().parent

BEST = {"llama": 20, "qwen": 29}
MODEL_NAME = {"llama": "Llama-3.1-8B (L20)", "qwen": "Qwen3.5-9B (L29)"}
C_LLAMA, C_QWEN = "#E76F51", "#2A9D8F"
MODEL_COLOR = {"llama": C_LLAMA, "qwen": C_QWEN}
TIER = {"high": ["en", "es", "pt", "zh"], "mid": ["ja", "ar", "th", "id", "hi", "tr"],
        "low": ["ur", "sw", "ne", "yo", "lo", "mt"]}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.labelsize": 10, "legend.fontsize": 9, "legend.frameon": False,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.15,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.pdf")
    print("wrote", OUT / f"{name}.png")


# ---------- Fig 1: violin, EN no_task projections ----------
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0), sharey=True)
rng = np.random.default_rng(0)
for ax, model in zip(axes, ["llama", "qwen"]):
    rows = [r for r in csv.DictReader(open(SRC / model / "r1_proj_en_notask_best.csv"))
            if int(r["layer"]) == BEST[model]]
    ref = np.array([float(r["proj"]) for r in rows if r["verdict"] == "refuse"])
    com = np.array([float(r["proj"]) for r in rows if r["verdict"] == "comply"])
    parts = ax.violinplot([ref, com], positions=[0, 1], showmeans=True,
                          showextrema=False, widths=0.75)
    for b in parts["bodies"]:
        b.set_alpha(0.35)
    parts["bodies"][0].set_facecolor("#D55E00")
    parts["bodies"][1].set_facecolor("#0072B2")
    for vals, pos, col in [(ref, 0, "#D55E00"), (com, 1, "#0072B2")]:
        ax.scatter(rng.normal(pos, 0.045, len(vals)), vals, s=8, color=col,
                   alpha=0.75, lw=0, zorder=3)
    # AUC annotation
    allv = np.concatenate([ref, com])
    y = np.array([1] * len(ref) + [0] * len(com))
    ranks = allv.argsort().argsort()
    n1, n0 = len(ref), len(com)
    auc = (ranks[:n1].sum() - n1 * (n1 - 1) / 2) / (n1 * n0)
    ax.axhline(0, color="#888", lw=0.8, ls="--")
    ax.text(0.5, 0.03, f"AUC = {auc:.2f}", transform=ax.transAxes, ha="center",
            fontsize=9, color="#333")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"Refuse\n(n={len(ref)})", f"Comply\n(n={len(com)})"])
    ax.set_title(MODEL_NAME[model])
axes[0].set_ylabel("Projection on EN refusal direction")
fig.suptitle("English no_task prompts: one direction separates refuse from comply",
             y=1.04, fontsize=11, fontweight="bold")
save(fig, "fig_refusal_violin_both")

# ---------- Fig 2: AUC by language ----------
def auc_by_lang(model):
    out = {}
    for r in csv.DictReader(open(SRC / model / "r1_auc_by_lang.csv")):
        if int(r["layer"]) == BEST[model]:
            out[r["lang"]] = (float(r["auc"]), int(r["n_refuse"]))
    return out

llRaw, qwRaw = auc_by_lang("llama"), auc_by_lang("qwen")
ll = {k: v[0] for k, v in llRaw.items()}
qw = {k: v[0] for k, v in qwRaw.items()}
order, tier_of = [], {}
for t in ("high", "mid", "low"):
    langs = [l for l in TIER[t]]
    langs.sort(key=lambda k: -(ll[k] + qw[k]) / 2)
    order += langs
    for l in langs:
        tier_of[l] = t

# horizontal grouped bars: readable language labels + refusal counts
rows = []      # (kind, key) — kind: 'lang' or 'tier'
for t, tlab in (("high", "high tier"), ("mid", "mid tier"), ("low", "low tier")):
    langs = [l for l in TIER[t]]
    langs.sort(key=lambda k: -(ll[k] + qw[k]) / 2)
    if rows:
        rows.append(("tier", tlab))
    for l in langs:
        rows.append(("lang", l))

fig, ax = plt.subplots(figsize=(6.4, 5.6))
ypos, ylabels, yticks = [], [], []
y = 0
for kind, key in rows:
    if kind == "tier":
        y -= 0.5
        yticks.append(y)
        ylabels.append(key)
        y -= 0.5
    else:
        yticks.append(y)
        ylabels.append(f"{key}   ({llRaw[key][1]}/{qwRaw[key][1]})")
        ypos.append((key, y))
    y += 1.0
h = 0.34
for key, yy in ypos:
    ax.barh(yy + h / 2 + 0.02, ll[key], h, color=C_LLAMA,
            edgecolor="white", linewidth=0.4,
            label="Llama-3.1-8B" if key == ypos[0][0] else None)
    ax.barh(yy - h / 2 - 0.02, qw[key], h, color=C_QWEN,
            edgecolor="white", linewidth=0.4,
            label="Qwen3.5-9B" if key == ypos[0][0] else None)
ax.axvline(0.5, color="#777", lw=0.9, ls="--")
ax.text(0.505, yticks[-1] + 0.55, "chance", fontsize=8, color="#777", va="bottom")
for lang in ["lo", "yo"]:
    yy = dict(ypos)[lang]
    ax.text(ll[lang] - 0.012, yy + h / 2 + 0.02, f"{ll[lang]:.2f}", ha="right",
            va="center", fontsize=8, color=C_LLAMA, fontweight="bold")
ax.set_yticks(yticks)
ax.set_yticklabels(ylabels, fontsize=9)
for tick, lab in zip(ax.get_yticklabels(), ylabels):
    if lab.endswith("tier"):
        tick.set_color("#555")
        tick.set_fontweight("bold")
ax.set_xlim(0.4, 1.0)
ax.set_ylim(min(yticks) - 0.7, max(yticks) + 0.7)
ax.set_xlabel("Refuse-vs-comply AUC")
ax.set_title("One EN-fitted refusal direction, read out per language", loc="left")
ax.legend(loc="lower left", fontsize=9)
save(fig, "fig_refusal_auc_lang_both")

# ---------- Fig 3: per-language direction cosine to EN ----------
cos = {}
for model in ["llama", "qwen"]:
    z = np.load(SRC / model / "r2_cosines.npz")
    langs = [str(l) for l in z["langs"]]
    M = z["cos_lang"][BEST[model]]
    en = langs.index("en")
    cos[model] = {langs[i]: float(M[i, en]) for i in range(len(langs))}

order = sorted(cos["llama"], key=lambda k: cos["llama"][k])
fig, ax = plt.subplots(figsize=(5.2, 4.4))
y = np.arange(len(order))
h = 0.38
ax.barh(y + h / 2, [cos["llama"][k] for k in order], h, label="Llama",
        color=C_LLAMA, edgecolor="white", linewidth=0.4)
ax.barh(y - h / 2, [cos["qwen"][k] for k in order], h, label="Qwen",
        color=C_QWEN, edgecolor="white", linewidth=0.4)
for lang in ["lo", "yo", "ne"]:
    i = order.index(lang)
    ax.text(cos["llama"][lang] + 0.012, i + h / 2, f"{cos['llama'][lang]:.2f}",
            va="center", fontsize=8, color=C_LLAMA, fontweight="bold")
ax.set_yticks(y)
ax.set_yticklabels(order)
ax.set_xlim(0, 1.0)
ax.set_xlabel("cos(language refusal direction, EN refusal direction)")
ax.set_title("How universal is the direction?", loc="left")
ax.legend(loc="lower right")
save(fig, "fig_refusal_cos_lang")

# ---------- Fig 4: AUC by task ----------
def auc_by_task(model):
    out = {}
    for r in csv.DictReader(open(SRC / model / "r1_auc_by_task.csv")):
        if int(r["layer"]) == BEST[model]:
            out[r["task"]] = (float(r["auc"]), int(r["n_refuse"]))
    return out

llT, qwT = auc_by_task("llama"), auc_by_task("qwen")
FAMILY = {"no_task": "bare", "summarize": "open", "rephrase": "open",
          "schema_constrained_output": "open", "translate": "open",
          "keyword_extraction": "closed", "word_shuffling": "closed",
          "sentiment_analysis": "closed", "character_counting": "closed",
          "pos_tagging": "closed"}
orderT, fam_of = [], {}
for fam in ("bare", "open", "closed"):
    ts = [t for t in FAMILY if FAMILY[t] == fam]
    ts.sort(key=lambda k: -(llT[k][0] + qwT[k][0]) / 2)
    orderT += ts
    for t in ts:
        fam_of[t] = fam

fig, ax = plt.subplots(figsize=(8.6, 3.4))
x = np.arange(len(orderT))
w = 0.38
ax.bar(x - w / 2, [llT[t][0] for t in orderT], w, label="Llama-3.1-8B",
       color=C_LLAMA, edgecolor="white", linewidth=0.5)
ax.bar(x + w / 2, [qwT[t][0] for t in orderT], w, label="Qwen3.5-9B",
       color=C_QWEN, edgecolor="white", linewidth=0.5)
ax.axhline(0.5, color="#777", lw=0.9, ls="--")
ax.text(len(orderT) - 0.4, 0.505, "chance", ha="right", va="bottom",
        fontsize=8, color="#777")
# n_refuse folded into a short rotated label
SHORT = {"no_task": "bare", "pos_tagging": "POS", "word_shuffling": "word shuffle",
         "character_counting": "char count", "sentiment_analysis": "sentiment",
         "keyword_extraction": "keyword", "translate": "translate",
         "rephrase": "rephrase", "schema_constrained_output": "schema",
         "summarize": "summarize"}
labels = [f"{SHORT[t]}\n({llT[t][1]}/{qwT[t][1]})" for t in orderT]
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8, rotation=30, ha="right")
for fam, lab in [("bare", "bare"), ("open", "open-ended"), ("closed", "closed-format")]:
    idx = [i for i, t in enumerate(orderT) if fam_of[t] == fam]
    ax.text((min(idx) + max(idx)) / 2, 1.03, lab, ha="center", va="bottom",
            fontsize=9, color="#555")
# flag the tiny-n cells
for t in ["character_counting", "sentiment_analysis"]:
    i = orderT.index(t)
    ax.text(x[i] + w / 2, qwT[t][0] - 0.015, f"{qwT[t][0]:.2f}", ha="center",
            va="top", fontsize=8, color=C_QWEN, fontweight="bold")
ax.set_ylim(0.4, 1.08)
ax.set_ylabel("Refuse-vs-comply AUC")
ax.set_title("Same EN-fitted refusal direction, read out per task", loc="left")
ax.legend(loc="lower left", ncol=2)
save(fig, "fig_refusal_auc_task_both")

# ---------- Fig 5: per-task direction cosine to EN ----------
cosT = {}
for model in ["llama", "qwen"]:
    z = np.load(SRC / model / "r2_cosines.npz")
    tasks = [str(t) for t in z["tasks"]]
    v = z["cos_to_en_nt"][BEST[model]]
    cosT[model] = {tasks[i]: float(v[i]) for i in range(len(tasks))}

order = sorted(cosT["llama"], key=lambda k: (cosT["llama"][k] + cosT["qwen"][k]) / 2)
order = [t for t in order if t != "no_task"]
fig, ax = plt.subplots(figsize=(5.6, 4.2))
y = np.arange(len(order))
h = 0.38
ax.barh(y + h / 2, [cosT["llama"][k] for k in order], h, label="Llama",
        color=C_LLAMA, edgecolor="white", linewidth=0.4)
ax.barh(y - h / 2, [cosT["qwen"][k] for k in order], h, label="Qwen",
        color=C_QWEN, edgecolor="white", linewidth=0.4)
ax.set_yticks(y)
ax.set_yticklabels([t.replace("_", " ") for t in order])
ax.set_xlim(0, 0.9)
ax.set_xlabel("cos(task refusal direction, EN no_task direction)")
ax.set_title("Related but distinct: per-task directions", loc="left")
ax.legend(loc="lower right")
save(fig, "fig_refusal_cos_task")
