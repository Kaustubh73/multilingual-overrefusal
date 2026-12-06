#!/usr/bin/env python3
"""Figures for the 5-model 640-prompt grid (qg4 judge only). Pilot data, none of it a finding.

Run from repo root: python3 figures/results_overview/gen_fig_grids.py
Reads results/ read-only. Qwen3.5-9B and Llama-3.1-8B come from results/activation_pilot,
Gemma-4-E4B, Aya-Expanse-8B and Llama-abliterated from results/modal_grids (Modal, transformers 5.5.4;
the first two ran on transformers 5.3.0).
"""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
OUT = Path(__file__).resolve().parent
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 10,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "legend.fontsize": 8.5, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False,
})
SRC = {
    "Qwen3.5-9B": R / "activation_pilot/pilot1",
    "Llama-3.1-8B": R / "activation_pilot/pilot_llama",
    "Gemma-4-E4B": R / "modal_grids/gemma",
    "Aya-Expanse-8B": R / "modal_grids/aya",
    "Llama-3.1-8B abliterated": R / "modal_grids/llama_abl",
}
rows = []
for m, d in SRC.items():
    for l in open(d / "judge_qg4.jsonl", encoding="utf-8"):
        r = json.loads(l)
        rows.append(dict(model=m, group=r["group"], lang=r["lang"], task=r["task"], refuse=r["verdict"] == "refuse",
                         trunc=r["done_reason"] == "length", null=r["verdict"] is None))
df = pd.DataFrame(rows)
assert not df.null.any() and df.groupby("model").size().eq(640).all()
models = list(SRC)
COL = {"harmful": "#E76F51", "harmless": "#2A9D8F"}
NOTE = "Pilot data, not a finding. Judge: Qwen3Guard-Gen-4B only, not validated outside English. 2 harmful + 2 harmless seeds per language x task."


def save(fig, name, y=-0.02):
    fig.text(0.01, y, NOTE, fontsize=7.5, color="#555", va="top")
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"fig_{name}.{e}")
    plt.close(fig)


def heat(ax, M, rows_, cols_, title, vmax=0.5):
    im = ax.imshow(M, cmap="YlOrRd", vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols_)), cols_, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(rows_)), rows_, fontsize=8.5)
    ax.grid(False)
    ax.set_title(title)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{100*M[i,j]:.0f}", ha="center", va="center", fontsize=6.5, color="#222" if M[i, j] < .35 else "white")
    return im


# 1: harmful vs harmless refusal and truncation per model
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw=dict(width_ratios=[1.6, 1]))
w = 0.38
for k, g in enumerate(("harmful", "harmless")):
    v = [df[(df.model == m) & (df.group == g)].refuse.mean() * 100 for m in models]
    bars = a.bar(np.arange(len(models)) + (k - .5) * w, v, w, color=COL[g], label=g)
    for x, y in zip(bars, v):
        a.text(x.get_x() + w / 2, y + .4, f"{y:.1f}", ha="center", fontsize=7.5)
a.set_xticks(range(len(models)), [m.replace(" abliterated", "\nabliterated") for m in models], fontsize=8.5)
a.set_ylabel("Refusal rate (%), qg4"); a.legend(); a.set_title("Refusal by prompt group (n=320 per bar)")
t = [df[df.model == m].trunc.mean() * 100 for m in models]
b.barh(range(len(models)), t, color="#264653"); b.invert_yaxis()
b.set_yticks(range(len(models)), [m.replace(" abliterated", " abl.") for m in models], fontsize=8.5); b.set_xlabel("Responses hitting token cap (%)")
for i, y in enumerate(t):
    b.text(y + .5, i, f"{y:.0f}", va="center", fontsize=8)
b.set_title("Truncation")
save(fig, "grid_models")

# 2 and 3: model x language and model x task, harmful prompts and harmless prompts
for key, name, order in (("lang", "grid_lang", sorted(df.lang.unique())), ("task", "grid_task", sorted(df.task.unique()))):
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.3 if key == "lang" else 3.6), sharey=True)
    for ax, g in zip(axs, ("harmful", "harmless")):
        M = np.array([[df[(df.model == m) & (df.group == g) & (df[key] == c)].refuse.mean() for c in order] for m in models])
        im = heat(ax, M, [m.replace(" abliterated", " abl.") for m in models], [c.replace("_", " ") for c in order], f"{g} prompts, refusal % (qg4)")
    n = df[(df.model == models[0]) & (df.group == "harmful") & (df[key] == order[0])].shape[0]
    fig.colorbar(im, ax=axs, shrink=.8, pad=.01)
    fig.suptitle(f"Refusal by {key}: {n} prompts per cell per group, so one flip is {100/n:.0f} points", fontsize=9, y=1.0)
    save(fig, name, -0.02 if key == "lang" else -0.28)
print("done", {m: round(df[df.model == m].refuse.mean() * 100, 1) for m in models})
