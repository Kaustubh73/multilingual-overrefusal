#!/usr/bin/env python3
"""Fig: refusal-direction AUC by language, Llama vs Qwen, best layers (R1).

One EN no_task direction per model, projected onto all 16 languages.
Highlights lo/yo (where Llama breaks). Slides figure.
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results" / "n30_readouts"
OUT = Path(__file__).resolve().parent

BEST = {"llama": 20, "qwen": 29}
TIER = {  # fixed tiers from the study design
    "high": ["en", "es", "pt", "zh"],
    "mid": ["ja", "ar", "th", "id", "hi", "tr"],
    "low": ["ur", "sw", "ne", "yo", "lo", "mt"],
}
TIER_COLOR = {"high": "#264653", "mid": "#2A9D8F", "low": "#E76F51"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.labelsize": 10, "legend.fontsize": 9, "legend.frameon": False,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.15,
})

def load(model):
    out = {}
    with open(SRC / model / "r1_auc_by_lang.csv") as f:
        for row in csv.DictReader(f):
            if int(row["layer"]) == BEST[model]:
                out[row["lang"]] = float(row["auc"])
    return out

llama, qwen = load("llama"), load("qwen")
langs = sorted(llama, key=lambda k: (["high", "mid", "low"].index(next(t for t, ms in TIER.items() if k in ms)), -(llama[k] + qwen[k]) / 2))

fig, ax = plt.subplots(figsize=(6.9, 3.0))
x = np.arange(len(langs))
w = 0.38
for i, (data, model) in enumerate([(llama, "Llama-3.1-8B (L20)"), (qwen, "Qwen3.5-9B (L29)")]):
    vals = [data[k] for k in langs]
    cols = [TIER_COLOR[next(t for t, ms in TIER.items() if k in ms)] for k in langs]
    ax.bar(x + (i - 0.5) * w, vals, w * 0.94, label=model, color=cols,
           edgecolor="white", linewidth=0.5, alpha=1.0 if i else 0.75)
ax.axhline(0.5, color="#999", lw=0.9, ls="--")
ax.text(len(langs) - 0.4, 0.505, "chance", ha="right", va="bottom", fontsize=8, color="#777")
ax.set_xticks(x)
ax.set_xticklabels(langs)
ax.set_ylabel("Refuse-vs-comply AUC")
ax.set_ylim(0.4, 1.02)
ax.set_title("One refusal direction (fit on EN no_task) read out per language", loc="left")
handles = [plt.Rectangle((0, 0), 1, 1, color=TIER_COLOR[t]) for t in ("high", "mid", "low")]
ax.legend(handles + [plt.Line2D([], [], color="none")],
          ["high tier", "mid tier", "low tier", ""], ncol=4, loc="lower left")
# annotate Llama's break
for lang, note in [("lo", "0.55"), ("yo", "0.73")]:
    i = langs.index(lang)
    ax.annotate(f"Llama {lang}={note}", xy=(x[i] - w / 2, llama[lang]),
                xytext=(x[i] - 1.0, 0.44), fontsize=8, color="#B03A2E",
                arrowprops=dict(arrowstyle="-", color="#B03A2E", lw=0.7))
fig.savefig(OUT / "fig_r1_auc_lang_both.png")
fig.savefig(OUT / "fig_r1_auc_lang_both.pdf")
print("wrote", OUT / "fig_r1_auc_lang_both.png")
