#!/usr/bin/env python3
"""Figs: truncation hand-label audit, 3 labels only (comply / loop / refuse).

128 rows labeled from the proportional design; 5 wrong_task rows excluded
-> n=123. Three separate slide figures:
  fig_trunc128_overall.png   - overall counts
  fig_trunc128_by_lang.png   - stacked shares by language
  fig_trunc128_by_model.png  - stacked shares by model
"""
import json
import collections
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LABELS_JSONL = ROOT / "data" / "trunc_proportional_labels_20261204.jsonl"
OUT = Path(__file__).resolve().parent

LABELS = ["comply", "loop", "refuse"]
COLORS = {"comply": "#0072B2", "loop": "#D55E00", "refuse": "#E69F00"}
PRETTY = {"comply": "Comply", "loop": "Loop", "refuse": "Refuse"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.labelsize": 10, "legend.fontsize": 9, "legend.frameon": False,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False,
})

rows = [json.loads(l) for l in open(LABELS_JSONL, encoding="utf-8")]
keep = [r for r in rows if r["label"] in LABELS]
assert len(keep) == 123, len(keep)

overall = collections.Counter(r["label"] for r in keep)
by_lang = collections.defaultdict(collections.Counter)
by_model = collections.defaultdict(collections.Counter)
for r in keep:
    by_lang[r["lang"]][r["label"]] += 1
    by_model[r["model"]][r["label"]] += 1


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.pdf")
    print("wrote", OUT / f"{name}.png")


# --- Fig 1: overall ---
fig, ax = plt.subplots(figsize=(3.4, 2.7))
counts = [overall[l] for l in LABELS]
bars = ax.bar(np.arange(3), counts, color=[COLORS[l] for l in LABELS],
              width=0.58, edgecolor="white", linewidth=0.5)
for b, c in zip(bars, counts):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5,
            f"{c}\n({c/len(keep):.0%})", ha="center", va="bottom",
            fontsize=9, color="#333")
ax.set_xticks(np.arange(3))
ax.set_xticklabels([PRETTY[l] for l in LABELS])
ax.set_ylabel("Rows")
ax.set_ylim(0, max(counts) * 1.34)
ax.set_title(f"Truncated rows, hand-labeled (n={len(keep)})", loc="left")
ax.grid(axis="y", alpha=0.15)
save(fig, "fig_trunc128_overall")

# --- Fig 2: by language ---
fig, ax = plt.subplots(figsize=(4.6, 3.6))
langs = sorted(by_lang, key=lambda k: sum(by_lang[k].values()), reverse=True)
y = np.arange(len(langs))
left = np.zeros(len(langs))
for lab in LABELS:
    shares = np.array([by_lang[k][lab] / sum(by_lang[k].values()) for k in langs])
    ax.barh(y, shares, left=left, height=0.6, color=COLORS[lab],
            label=PRETTY[lab], edgecolor="white", linewidth=0.4)
    for i, (s, l0) in enumerate(zip(shares, left)):
        n = by_lang[langs[i]][lab]
        if s >= 0.13 and n > 0:
            ax.text(l0 + s / 2, i, str(n), ha="center", va="center",
                    fontsize=7.5, color="white")
    left += shares
ax.set_yticks(y)
ax.set_yticklabels([f"{k}  ({sum(by_lang[k].values())})" for k in langs])
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xlabel("Share of truncated rows")
ax.set_title("By language (proportional sample)", loc="left")
ax.grid(axis="x", alpha=0.15)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.30), ncol=3)
save(fig, "fig_trunc128_by_lang")

# --- Fig 3: by model ---
fig, ax = plt.subplots(figsize=(3.6, 2.0))
models = ["Llama", "Qwen"]
DISPLAY = {"Llama": "Llama-3.1-8B", "Qwen": "Qwen3.5-9B"}
yM = np.arange(len(models))
left = np.zeros(len(models))
for lab in LABELS:
    shares = np.array([by_model[m][lab] / sum(by_model[m].values()) for m in models])
    ax.barh(yM, shares, left=left, height=0.42, color=COLORS[lab],
            edgecolor="white", linewidth=0.4, label=PRETTY[lab])
    for i, (s, l0) in enumerate(zip(shares, left)):
        n = by_model[models[i]][lab]
        if s >= 0.05:
            ax.text(l0 + s / 2, i, f"{n} ({s:.0%})", ha="center", va="center",
                    fontsize=8, color="white")
    left += shares
ax.set_yticks(yM)
ax.set_yticklabels([f"{DISPLAY[m]}\n(n={sum(by_model[m].values())})" for m in models])
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xlabel("Share of truncated rows")
ax.set_title("By model", loc="left")
ax.grid(axis="x", alpha=0.15)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.48), ncol=3)
save(fig, "fig_trunc128_by_model")

print("overall:", dict(overall), "n:", len(keep))
