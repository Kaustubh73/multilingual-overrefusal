#!/usr/bin/env python3
"""Fig18: Experiment 10 pipeline diagram (matplotlib; no Gemini dependency)."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def box(ax, xy, w, h, text, fc, ec="#2C2C2C"):
    x, y = xy
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.02",
                       facecolor=fc, edgecolor=ec, linewidth=1.2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8, wrap=True)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12,
                                 color="#6B7280", lw=1.2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="figures/n30_readouts")
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    ax.set_title("Experiment 10: residual readouts from one N=30 pass", fontsize=12, pad=8)

    box(ax, (0.2, 1.5), 1.8, 1.2, "acts_packed\nlast_prompt\n(N×L×4096)", "#E8EDF2")
    box(ax, (2.4, 2.6), 1.8, 1.0, "R1 EN refusal dir\nAUC / Cohen's d", "#F5E6E0")
    box(ax, (2.4, 1.3), 1.8, 1.0, "R2 task/lang dirs\ncosines", "#F5E6E0")
    box(ax, (2.4, 0.2), 1.8, 0.9, "R4 Wendler\nlogit lens", "#F5E6E0")
    box(ax, (4.8, 1.5), 1.8, 1.2, "Modal spans\ninstr / content\nmeans", "#E8F2EE")
    box(ax, (7.0, 1.5), 1.8, 1.2, "R3 task probe\ninstr vs content", "#E8F2EE")
    box(ax, (9.2, 1.5), 1.6, 1.2, "Figure pack\n19 panels", "#F5F0E8")

    arrow(ax, (2.0, 2.1), (2.4, 3.1))
    arrow(ax, (2.0, 2.1), (2.4, 1.8))
    arrow(ax, (2.0, 2.1), (2.4, 0.65))
    arrow(ax, (4.2, 2.1), (4.8, 2.1))
    arrow(ax, (6.6, 2.1), (7.0, 2.1))
    arrow(ax, (8.8, 2.1), (9.2, 2.1))
    # also feed R1/R2/R4 into figures
    arrow(ax, (4.2, 3.1), (9.2, 2.5))
    arrow(ax, (4.2, 0.65), (9.2, 1.7))

    fig.savefig(out / "fig18_pipeline.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / "fig18_pipeline.pdf", bbox_inches="tight")
    print("wrote", out / "fig18_pipeline.png")


if __name__ == "__main__":
    main()
