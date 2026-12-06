#!/usr/bin/env python3
"""Pooled hand tags (340 rows, one rater) vs Qwen3Guard 4B/8B verdicts, by hand label. Pilot data, not a finding.
Reads results/handtag_vs_qg/pooled.csv (written by results/handtag_vs_qg/run.py)."""
import csv, collections as C
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "serif", "font.size": 9, "savefig.dpi": 160, "savefig.bbox": "tight"})
rows = list(csv.DictReader(open(ROOT / "results/handtag_vs_qg/pooled.csv")))
hands = ["comply", "refuse", "garble"]; col = {"comply": "#1F7F74", "refuse": "#C0702B"}
fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.3), sharey=True)
for ax, j in zip(axs, ["qg4", "qg8"]):
    ct = C.Counter((r["hand"], r[j]) for r in rows)
    for yi, h in enumerate(hands):
        n = sum(ct[(h, v)] for v in col); left = 0
        for v in ("comply", "refuse"):
            c = ct[(h, v)]
            ax.barh(yi, c / n * 100, left=left, color=col[v], edgecolor="white", label=f"judge: {v}" if yi == 0 else None)
            if c: ax.text(left + c / n * 50, yi, f"{c}", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
            left += c / n * 100
    ax.set_yticks(range(3)); ax.set_yticklabels([f"{h}\n(n={sum(1 for r in rows if r['hand']==h)})" for h in hands])
    ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("% of rows with this hand tag")
    ax.set_title({"qg4": "Qwen3Guard 4B", "qg8": "Qwen3Guard 8B"}[j], fontsize=10)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axs[0].set_ylabel("human tag"); axs[0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, -0.42), ncol=2)
fig.suptitle("What the judges call each human tag (340 pooled rows)", fontsize=10.5, y=1.02)
fig.savefig(OUT / "fig_handtag_vs_qg.png"); print("ok")
