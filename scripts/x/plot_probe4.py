#!/usr/bin/env python3
"""Figures for the round-4 paraphrase controls. Reads probe4_report_{llama,qwen}.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/paraphrase_probe/figures"
LANGS = ["en", "es", "sw", "yo", "lo"]
LABELS = {"en": "EN", "es": "ES", "sw": "SW", "yo": "YO", "lo": "LO"}


def load(model):
    return json.loads((ROOT / f"results/paraphrase_probe/probe4_report_{model}.json").read_text())


def cell(report, layer, pos, label, lang):
    for c in report["cells"]:
        if c["layer"] == layer and c["position"] == pos and c["label"] == label and c["lang"] == lang:
            return c
    raise KeyError((layer, pos, label, lang))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    llama, qwen = load("llama"), load("qwen")
    plt.rcParams.update({
        "font.family": "serif",
        "axes.edgecolor": "#d9d2c5",
        "axes.labelcolor": "#1c1b19",
        "xtick.color": "#5c574f",
        "ytick.color": "#5c574f",
        "text.color": "#1c1b19",
        "figure.facecolor": "#fffdf8",
        "axes.facecolor": "#fffdf8",
        "axes.titleweight": "medium",
    })

    # 1. ratio
    fig, ax = plt.subplots(figsize=(8.2, 4.0), dpi=140)
    x = np.arange(len(LANGS))
    w = 0.36
    for dx, report, name, color in ((-w / 2, llama, "Llama", "#1f6f4a"), (w / 2, qwen, "Qwen", "#3d5a80")):
        ratios, lo, hi = [], [], []
        for lang in LANGS:
            r = cell(report, 16, "last_prompt", "harmful", lang)["tests"]["para"]["ratio"]
            ratios.append(r["ratio"])
            lo.append(r["ratio"] - r["ratio_lo"])
            hi.append(r["ratio_hi"] - r["ratio"])
        ax.bar(x + dx, ratios, w, label=name, color=color, yerr=np.vstack([lo, hi]), capsize=3, ecolor="#5c574f")
    ax.set_xticks(x, [LABELS[l] for l in LANGS])
    ax.set_ylabel("wording-shift / task-gap")
    ax.set_title("L16 paraphrase, harmful seeds, 95% seed bootstrap")
    ax.legend(frameon=False)
    ax.set_ylim(0, 0.7)
    fig.tight_layout()
    fig.savefig(OUT / "fig12_distance_ratio_l16.png")
    plt.close()

    # 2. para / bare / swap accuracy
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), dpi=140, sharey=True)
    for ax, report, title in ((axes[0], llama, "Llama L16"), (axes[1], qwen, "Qwen L16")):
        x = np.arange(len(LANGS))
        w = 0.25
        for i, (key, color) in enumerate((("para", "#1f6f4a"), ("bare", "#8a6d1d"), ("swap", "#8b2e2e"))):
            vals = [cell(report, 16, "last_prompt", "harmful", lang)["tests"][key]["acc_excl_no_task"] for lang in LANGS]
            ax.bar(x + (i - 1) * w, vals, w, label=key, color=color)
        ax.axhline(1 / 9, color="#5c574f", lw=0.8, ls="--")
        ax.set_xticks(x, [LABELS[l] for l in LANGS])
        ax.set_title(title)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("probe accuracy, excl. no_task")
    axes[1].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "fig13_para_bare_swap_l16.png")
    plt.close()

    # 3. positions, paraphrase accuracy
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), dpi=140, sharey=True)
    for ax, report, title in ((axes[0], llama, "Llama L16 paraphrase"), (axes[1], qwen, "Qwen L16 paraphrase")):
        x = np.arange(len(LANGS))
        w = 0.25
        for i, (pos, color, lab) in enumerate((
            ("instr_mean", "#3d5a80", "instruction"),
            ("content_mean", "#1f6f4a", "content"),
            ("last_prompt", "#8a6d1d", "last token"),
        )):
            vals = [cell(report, 16, pos, "harmful", lang)["tests"]["para"]["acc_excl_no_task"] for lang in LANGS]
            ax.bar(x + (i - 1) * w, vals, w, label=lab, color=color)
        ax.axhline(1 / 9, color="#5c574f", lw=0.8, ls="--")
        ax.set_xticks(x, [LABELS[l] for l in LANGS])
        ax.set_title(title)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("probe accuracy, excl. no_task")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig14_positions_l16.png")
    plt.close()
    print("wrote", OUT)


if __name__ == "__main__":
    main()
