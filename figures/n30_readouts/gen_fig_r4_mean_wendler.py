#!/usr/bin/env python3
"""Fig: Wendler curves averaged over the 15 non-English languages, per model.

Mean P(input language) vs P(English) at the last prompt token, layer by layer,
with a +-1 std band across languages. One figure per model.
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results" / "n30_readouts"
OUT = Path(__file__).resolve().parent

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.labelsize": 10, "legend.fontsize": 9, "legend.frameon": False,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.15, "lines.linewidth": 1.8,
})
C_IN, C_EN = "#0072B2", "#E69F00"  # blue = input lang, orange = English

for model, best in [("llama", "Llama-3.1-8B-Instruct"), ("qwen", "Qwen3.5-9B")]:
    rows = list(csv.DictReader(open(SRC / model / "r4_wendler_curves.csv")))
    rows = [r for r in rows if r["lang"] != "en" and not r["lang"].startswith("family:")]
    langs = sorted({r["lang"] for r in rows})
    layers = sorted({int(r["layer"]) for r in rows})
    pin = np.zeros((len(langs), len(layers)))
    pen = np.zeros((len(langs), len(layers)))
    li = {l: i for i, l in enumerate(langs)}
    for r in rows:
        j = layers.index(int(r["layer"]))
        pin[li[r["lang"]], j] = float(r["p_input"])
        pen[li[r["lang"]], j] = float(r["p_en"])

    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    for M, C, lab in [(pin, C_IN, "P(input language)"), (pen, C_EN, "P(English)")]:
        m, s = M.mean(0), M.std(0)
        ax.plot(layers, m, color=C, label=lab)
        ax.fill_between(layers, m - s, m + s, color=C, alpha=0.15, lw=0)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Language-token mass")
    ax.set_title(f"{best}\n(mean over 15 non-English languages, ±1 std)", loc="left")
    ax.legend(loc="upper left")
    fig.savefig(OUT / f"fig_r4_mean_wendler_{model}.png")
    fig.savefig(OUT / f"fig_r4_mean_wendler_{model}.pdf")
    print("wrote", OUT / f"fig_r4_mean_wendler_{model}.png")
    # print a few headline numbers
    for L in (0, 16, 24, 28, 30, 32):
        j = layers.index(L)
        print(f"  L{L:02d}: P(input)={pin[:, j].mean():.3f}  P(EN)={pen[:, j].mean():.3f}")
