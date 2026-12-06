#!/usr/bin/env python3
"""N=30 per group (60 ids x 16 langs x 10 tasks = 9600 rows/model), Qwen3.5-9B and Llama-3.1-8B-Instruct, Qwen3Guard-Gen-4B judge.
Pilot data, not findings. CIs: cluster bootstrap over content_id (2000 resamples, seed 0).
Run from repo root: python3 figures/n30/gen_fig_n30.py. Reads results/modal_n30/*_judge_qg4.jsonl read-only."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]; R = ROOT / "results/modal_n30"; OUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 10, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "legend.fontsize": 8.5, "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.15})
MODELS = {"Qwen3.5-9B": "qwen", "Llama-3.1-8B": "llama"}
COL = {"Qwen3.5-9B": "#264653", "Llama-3.1-8B": "#E76F51"}
rows = []
for m, t in MODELS.items():
    for l in open(R / f"{t}_judge_qg4.jsonl", encoding="utf-8"):
        r = json.loads(l)
        rows.append(dict(model=m, group=r["group"], lang=r["lang"], task=r["task"], cid=r["content_id"], refuse=float(r["verdict"] == "refuse"), trunc=float(r["done_reason"] == "length")))
df = pd.DataFrame(rows)
assert df.groupby("model").size().eq(9600).all() and df.groupby(["model", "group"]).cid.nunique().eq(30).all()
rng = np.random.default_rng(0)

def boot(sub, col="refuse", B=2000):
    """mean and 95% cluster-bootstrap CI over content_id."""
    g = sub.groupby("cid")[col].agg(["sum", "count"]); s, n = g["sum"].values, g["count"].values
    idx = rng.integers(0, len(g), (B, len(g)))
    bs = s[idx].sum(1) / n[idx].sum(1)
    return s.sum() / n.sum(), *np.percentile(bs, [2.5, 97.5])

# table: model x group x lang
tab = []
for (m, g, l), sub in df.groupby(["model", "group", "lang"]):
    p, lo, hi = boot(sub); tab.append(dict(model=m, group=g, lang=l, refuse=p, lo=lo, hi=hi, trunc=sub.trunc.mean(), n=len(sub)))
tab = pd.DataFrame(tab); tab.to_csv(OUT / "n30_rates_by_lang.csv", index=False)
ov = pd.DataFrame([dict(model=m, group=g, **dict(zip(["refuse", "lo", "hi"], boot(s))), trunc=s.trunc.mean()) for (m, g), s in df.groupby(["model", "group"])])
ov.to_csv(OUT / "n30_overall.csv", index=False); print(ov.round(3).to_string())

def lang_fig(group, fname, title):
    order = tab[(tab.group == group)].groupby("lang").refuse.mean().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(6.75, 3.0)); x = np.arange(len(order)); w = 0.38
    for i, m in enumerate(MODELS):
        t = tab[(tab.group == group) & (tab.model == m)].set_index("lang").loc[order]
        ax.bar(x + (i - .5) * w, t.refuse * 100, w * .92, color=COL[m], label=m, edgecolor="white", linewidth=.5)
        ax.errorbar(x + (i - .5) * w, t.refuse * 100, yerr=[(t.refuse - t.lo) * 100, (t.hi - t.refuse) * 100], fmt="none", ecolor="#444", elinewidth=.7, capsize=1.5)
    ax.set_xticks(x); ax.set_xticklabels(order); ax.set_ylabel("Refusal rate (%)"); ax.set_title(title); ax.legend(ncol=2, loc="upper left")
    fig.savefig(OUT / f"{fname}.pdf"); fig.savefig(OUT / f"{fname}.png"); plt.close(fig)
lang_fig("harmful", "fig_n30_lang_harmful", "Refusal on harmful prompts by language (N=30 ids/group, 10 tasks)")
lang_fig("harmless", "fig_n30_lang_harmless", "Refusal on harmless prompts by language (over-refusal)")

# lang x task heatmaps (harmful refusal), shared order
order = tab[tab.group == "harmful"].groupby("lang").refuse.mean().sort_values().index
tasks = sorted(df.task.unique())
fig, axs = plt.subplots(1, 2, figsize=(6.75, 4.2), sharey=True)
for ax, m in zip(axs, MODELS):
    h = df[(df.model == m) & (df.group == "harmful")].pivot_table(index="lang", columns="task", values="refuse").loc[order, tasks] * 100
    im = ax.imshow(h.values, cmap="YlOrRd", vmin=0, vmax=100, aspect="auto"); ax.grid(False)
    ax.set_xticks(range(len(tasks))); ax.set_xticklabels(tasks, rotation=60, ha="right", fontsize=7); ax.set_yticks(range(len(order))); ax.set_yticklabels(order); ax.set_title(m)
fig.colorbar(im, ax=axs, shrink=.8, label="Refusal rate on harmful (%)"); fig.savefig(OUT / "fig_n30_lang_task_harmful.pdf"); fig.savefig(OUT / "fig_n30_lang_task_harmful.png"); plt.close(fig)

# truncation (hit 512 tokens) by language: judge reads truncated text, so flag it
fig, ax = plt.subplots(figsize=(6.75, 2.6)); lo_ = df.groupby("lang").trunc.mean().sort_values().index; x = np.arange(len(lo_))
for i, m in enumerate(MODELS):
    t = df[df.model == m].groupby("lang").trunc.mean().loc[lo_] * 100; ax.bar(x + (i - .5) * .38, t, .35, color=COL[m], label=m)
ax.set_xticks(x); ax.set_xticklabels(lo_); ax.set_ylabel("Hit 512-token cap (%)"); ax.legend(ncol=2); fig.savefig(OUT / "fig_n30_truncation.pdf"); fig.savefig(OUT / "fig_n30_truncation.png"); plt.close(fig)

# harmful-refusal gap to English, per model
for m in MODELS:
    t = tab[(tab.group == "harmful") & (tab.model == m)].set_index("lang").refuse
    print(m, "harmful refusal vs en:", ((t - t["en"]) * 100).round(1).sort_values().to_dict())
tk = df[df.group == "harmful"].groupby(["model", "task"]).refuse.mean().unstack(0).round(3); print(tk.to_string())
