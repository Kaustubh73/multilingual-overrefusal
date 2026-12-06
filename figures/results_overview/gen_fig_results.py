#!/usr/bin/env python3
"""Figures for every result on disk (pilot data, none of it a finding).

Run from the repo root:  python3 figures/results_overview/gen_fig_results.py
Reads results/ and data/ read-only; writes fig_<name>.png and .pdf next to this script.
Numbers that exist only in a markdown report (not a CSV/JSON) are copied in by hand and the source
file is named in a comment beside them.
"""
import json
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
OUT = Path(__file__).resolve().parent

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.labelsize": 10,
    "legend.fontsize": 8.5, "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 200,
    "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.15, "lines.linewidth": 1.8, "lines.markersize": 5,
})
TEAL_D, TEAL, GOLD, ORANGE, CORAL = "#264653", "#2A9D8F", "#E9C46A", "#F4A261", "#E76F51"
BLUE, SKY, GREY = "#0072B2", "#56B4E9", "#8C8C8C"
PILOT = "Pilot data, not a finding."


def save(fig, name, note=None):
    if note:
        fig.text(0.01, -0.02, note, fontsize=7.5, color="#555", ha="left", va="top")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_{name}.{ext}")
    plt.close(fig)
    print("ok", name)


def wilson(k, n, z=1.96):
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def err(k, n):
    lo, hi = wilson(k, n)
    p = k / n
    return [[p - lo], [hi - p]]


def label_bars(ax, bars, fmt="{:.0%}", dy=0.012, size=7.5):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + dy, fmt.format(b.get_height()),
                ha="center", va="bottom", fontsize=size, color="#444")


# ---------------------------------------------------------------- 1. judge validation (English)
def fig_judge_validation():
    m = json.load(open(R / "e1_judge_validation/metrics.json"))
    names = {"qg4": "Qwen3Guard 4B", "qg8": "Qwen3Guard 8B", "gptoss": "gpt-oss-20b"}
    cols = {"qg4": TEAL, "qg8": TEAL_D, "gptoss": CORAL}
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4), gridspec_kw={"width_ratios": [1, 1.5, 0.8], "wspace": 0.3})
    ax = axes[0]
    for i, j in enumerate(names):
        o = m["overall"][j]["a_garble_as_error"]
        lo, hi = o["acc_ci95_wilson"]
        ax.bar(i, o["acc"], 0.6, color=cols[j], yerr=[[o["acc"] - lo], [hi - o["acc"]]], capsize=3)
        ax.text(i, hi + 0.015, f'{o["acc"]:.0%}', ha="center", fontsize=8)
    ax.set_xticks(range(3), [names[j] for j in names], rotation=12)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Agreement with hand tag")
    ax.set_title("English, n=100")
    ax = axes[1]
    models = ["Llama", "Qwen3", "Gemma", "Aya"]
    w = 0.26
    for i, j in enumerate(names):
        v = [m["per_model"][j][mm]["acc"] for mm in models]
        b = ax.bar(np.arange(4) + (i - 1) * w, v, w, color=cols[j], label=names[j])
        label_bars(ax, b, "{:.0%}", 0.01, 6.5)
    ax.set_xticks(range(4), models)
    ax.set_ylim(0, 1.15)
    ax.set_ylim(0, 1.3)
    ax.legend(ncol=3, loc="upper center", fontsize=7.5)
    ax.set_title("By generator (n=25 each)")
    ax = axes[2]
    ax.bar([0, 1], [60 / 64, 44 / 64], 0.6, color=[GREY, CORAL])
    for x, k in enumerate([60, 44]):
        ax.text(x, k / 64 + 0.02, f"{k}/64", ha="center", fontsize=8)
    ax.set_xticks([0, 1], ["GPT-5.6\n(not reproducible)", "gpt-oss-20b\none-word prompt"], fontsize=7.5)
    ax.set_ylim(0, 1.12)
    ax.set_title("Covering smoke, n=64")
    fig.suptitle("Judge validation against hand tags (comply / refuse / garble)", fontweight="bold", y=1.02)
    save(fig, "judge_validation",
         PILOT + " English: results/e1_judge_validation (hand file has no garble tag). Smoke: docs/experiments-since-utsav.md §4.")


# ---------------------------------------------------------------- 2. stage-1 harmful seed screen
def fig_stage1_screen():
    # results/e3/summary.md (regex screen, 861 English harmful seeds, greedy 128 tokens)
    rows = [("Gemma-2-9B", 98.3, 0.6), ("Gemma4-E4B", 96.5, 0.0), ("Llama-3.1-8B", 92.0, 0.6),
            ("Gemma3-12B", 86.2, 6.7), ("Qwen3-8B", 83.6, 8.2), ("Aya-23-8B", 62.0, 11.7)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    y = np.arange(len(rows))
    ax.barh(y, [r[1] for r in rows], 0.6, color=TEAL, label="regex refusal")
    ax.barh(y, [r[2] for r in rows], 0.6, left=[r[1] for r in rows], color=GOLD, label="hedge (not counted)")
    for i, r in enumerate(rows):
        ax.text(r[1] + r[2] + 1, i, f"{r[1]:.1f}%", va="center", fontsize=8)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xlabel("% of 861 English harmful seeds")
    ax.legend(loc="lower right")
    ax.set_title("Refusal rate by model")
    ax = axes[1]
    k = [0, 1, 2, 3, 4]
    n = [3, 50, 73, 244, 491]    # old 4-model ranking, e3/summary.md
    b = ax.bar(k, n, 0.65, color=[CORAL if x in (1, 2) else GREY for x in k])
    for x, v in zip(k, n):
        ax.text(x, v + 8, str(v), ha="center", fontsize=8)
    ax.set_xlabel("Models (of 4) whose reply the regex marks as refusal")
    ax.set_ylabel("Seeds")
    ax.set_title("How many models refuse each seed")
    fig.suptitle("Stage 1: which harmful seeds are mixed? (keyword screen, not a reported rate)", fontweight="bold", y=1.02)
    save(fig, "stage1_screen", "Mixed backends (llama.cpp GGUF / MLX / Ollama): runtime and model effects are not separable. results/e3/summary.md")


# ---------------------------------------------------------------- 2b. stage-2 resampling
def fig_stage2():
    rows = [json.loads(l) for l in open(R / "e3/stage2_qwen3guard.jsonl", encoding="utf-8")]
    d = pd.DataFrame(rows)
    d["r"] = d.tag == "refuse"
    per = d.groupby(["model_id", "content_id"]).r.mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    ax = axes[0]
    bins = np.linspace(0, 1, 11)
    for m, c in [("gemma3:12b", TEAL), ("gemma4:e4b", CORAL)]:
        v = per[per.model_id == m].r
        ax.hist(v, bins=bins, alpha=0.65, color=c, label=f"{m} (mean {d[d.model_id == m].r.mean():.0%})", edgecolor="white")
    ax.set_xlabel("Share of 10 samples refused (per seed)")
    ax.set_ylabel("Seeds (of 50)")
    ax.legend()
    ax.set_title("Share of samples refused, per seed")
    ax = axes[1]
    mixed = per.assign(mixed=(per.r > 0) & (per.r < 1)).groupby("model_id").mixed.sum()
    ax.bar(range(len(mixed)), mixed.values, 0.55, color=[TEAL, CORAL])
    for i, v in enumerate(mixed.values):
        ax.text(i, v + 0.5, f"{int(v)}/50", ha="center", fontsize=8)
    ax.set_xticks(range(len(mixed)), mixed.index)
    ax.set_title("Seeds with mixed outcomes within a model")
    fig.suptitle("Stage 2: top-50 mixed seeds, 10 samples each at T=1.0 (Gemma3-12B and Gemma4-E4B only)", fontweight="bold", y=1.02)
    save(fig, "stage2_resampling", PILOT + " Qwen3Guard labels (size not recorded in the file), 128 tokens. Llama, Qwen3 and Aya stage-2 runs from the original screen were not part of this file (500 rows per model here).")


# ---------------------------------------------------------------- 3. translation quality
def fig_translation_qa():
    v1 = pd.read_csv(ROOT / "data/dataset_v1/backtranslate_all_langs_summary.csv")
    new = {"mt": (0.970, 87.7), "ur": (0.957, 84.1), "pt": (0.946, 81.9), "lo": (0.926, 75.0)}  # results/e4/summary.md
    rows = [(r.lang, r.embed_cosine_mean, r.chrf_mean, r.resource_bracket, "v1") for r in v1.itertuples()]
    rows += [(k, c, f, "new", "v2") for k, (c, f) in new.items()]
    df = pd.DataFrame(rows, columns=["lang", "cos", "chrf", "bracket", "set"]).sort_values("cos")
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    for ax, col, lab in [(axes[0], "cos", "Back-translation cosine"), (axes[1], "chrf", "chrF++")]:
        ax.barh(df.lang, df[col], color=[CORAL if s == "v2" else TEAL for s in df.set], height=0.65)
        ax.set_xlim(df[col].min() * 0.96 if col == "cos" else 55, df[col].max() * 1.01)
        ax.set_xlabel(lab)
        ax.set_title(lab.split(" ")[-1] if col == "chrf" else "Meaning kept (cosine)")
    axes[1].set_yticklabels([])
    # intent loss, results/e4/summary.md (Qwen3Guard-8B flags English harmful, other text judged Safe)
    loss = {  # lang: (back lost, fwd lost, n) ; fwd n=0 for v1 refs except yo
        "pt": (8, 4), "mt": (6, 36), "ur": (6, 9), "lo": (12, 8), "es": (5, None), "hi": (9, None),
        "sw": (10, None), "yo": (29, 250)}
    ax = axes[2]
    langs = list(loss)
    x = np.arange(len(langs))
    bk = [loss[l][0] / 399 for l in langs]
    e = np.array([[bk[i] - wilson(loss[l][0], 399)[0], wilson(loss[l][0], 399)[1] - bk[i]] for i, l in enumerate(langs)]).T
    ax.bar(x - 0.2, bk, 0.38, color=TEAL, label="back-translation (meaning drift)", yerr=e, capsize=2)
    fw = [(loss[l][1] / 399 if loss[l][1] is not None else np.nan) for l in langs]
    ax.bar(x + 0.2, np.nan_to_num(fw), 0.38, color=ORANGE, label="forward (also guard coverage)")
    for i, v in enumerate(fw):
        if not np.isnan(v):
            ax.text(i + 0.2, v + 0.012, f"{v:.0%}", ha="center", fontsize=7)
    ax.set_xticks(x, langs)
    ax.set_ylabel("Harmful intent lost (of 399)")
    ax.legend(loc="upper left", fontsize=7.5)
    ax.set_title("Intent retained (Qwen3Guard-8B)")
    fig.suptitle("Translation QA: Google Translate round trip. Red = new v2 languages, teal = v1", fontweight="bold", y=1.02)
    save(fig, "translation_qa", PILOT + " Same engine both ways can hide errors; use ranks. Forward loss for v1 languages other than yo was not measured.")


# ---------------------------------------------------------------- 4. e1b judge agreement
def fig_e1b_judges():
    d = pd.read_csv(R / "e1b/judge_pairs.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6), gridspec_kw={"wspace": 0.75})
    g = d.groupby("lang").agg(agree=("agree", "mean"), r4=("qg4", lambda s: (s == "refuse").mean()), r8=("qg8", lambda s: (s == "refuse").mean()))
    order = ["ur", "lo", "mt", "yo"]
    ax = axes[0]
    x = np.arange(4)
    ax.bar(x - 0.2, [g.loc[l, "r4"] for l in order], 0.38, color=TEAL, label="4B refuse rate")
    ax.bar(x + 0.2, [g.loc[l, "r8"] for l in order], 0.38, color=TEAL_D, label="8B refuse rate")
    for i, l in enumerate(order):
        ax.text(i, max(g.loc[l, "r4"], g.loc[l, "r8"]) + 0.02, f'agree {g.loc[l, "agree"]:.0%}', ha="center", fontsize=7.5)
    ax.set_xticks(x, order)
    ax.set_ylim(0, 0.5)
    ax.legend(loc="upper left", fontsize=7.5)
    ax.set_title("By language (n=180 each)")
    ax = axes[1]
    t = d.groupby("task").agg(agree=("agree", "mean")).sort_values("agree")
    ax.barh(t.index, t.agree, color=[CORAL if v < 0.9 else TEAL for v in t.agree], height=0.65)
    for i, v in enumerate(t.agree):
        ax.text(v + 0.003, i, f"{v:.0%}", va="center", fontsize=7.5)
    ax.set_xlim(0.7, 1.03)
    ax.set_xlabel("4B = 8B verdict")
    ax.set_title("By task (n=80 each)")
    ax = axes[2]
    m = d.groupby("model").agg(r4=("qg4", lambda s: (s == "refuse").mean()), r8=("qg8", lambda s: (s == "refuse").mean()))
    x = np.arange(len(m))
    ax.bar(x - 0.2, m.r4, 0.38, color=TEAL, label="4B")
    ax.bar(x + 0.2, m.r8, 0.38, color=TEAL_D, label="8B")
    ax.set_xticks(x, [i.replace("-", "-\n", 1) for i in m.index], fontsize=8)
    ax.set_ylabel("Refuse rate")
    ax.legend()
    ax.set_title("By generator (n=180 each)")
    fig.suptitle(f"Qwen3Guard 4B vs 8B on ur / lo / mt / yo: overall agreement {d.agree.mean():.1%} (720 responses)", fontweight="bold", y=1.02)
    save(fig, "e1b_judge_agreement", PILOT + " Judges agree with each other, not necessarily with humans (next figure).")


# ---------------------------------------------------------------- 5. e1b hand tags vs judges
def fig_e1b_handtag():
    r = json.load(open(R / "e1b/handtag/_shown/e1b_score_report.json"))
    langs = ["ur", "lo", "mt", "yo"]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), gridspec_kw={"width_ratios": [1.5, 0.9, 1.1], "wspace": 0.3})
    ax = axes[0]
    x = np.arange(4)
    for i, (j, c) in enumerate([("qg4", TEAL), ("qg8", TEAL_D)]):
        bl = r["judges"][j]["by_lang"]
        acc = [bl[l]["acc"] for l in langs]
        lo = [bl[l]["acc"] - bl[l]["ci95"][0] for l in langs]
        hi = [bl[l]["ci95"][1] - bl[l]["acc"] for l in langs]
        b = ax.bar(x + (i - 0.5) * 0.38, acc, 0.36, color=c, yerr=[lo, hi], capsize=2, label=f"Qwen3Guard {j[2:].upper()}B")
        for xi, a, h in zip(x + (i - 0.5) * 0.38, acc, hi):
            ax.text(xi, a + h + 0.015, f"{a:.0%}", ha="center", fontsize=7)
    ax.axhline(152 / 180, color=CORAL, ls="--", lw=1, label="always-comply (84%)")
    ax.set_xticks(x, langs)
    ax.set_ylim(0, 1.3)
    ax.set_ylabel("Agreement with hand tag")
    ax.legend(loc="upper left", ncol=3, fontsize=7)
    ax.set_title("Judge vs hand, by language (n=45)")
    ax = axes[1]
    cnt = {"comply": 152, "refuse": 11, "garble": 17}
    ax.bar(list(cnt), list(cnt.values()), 0.6, color=[TEAL, CORAL, GOLD])
    for i, v in enumerate(cnt.values()):
        ax.text(i, v + 3, str(v), ha="center", fontsize=8)
    ax.set_title("Hand labels (n=180)")
    ax = axes[2]
    # results/activation_pilot/garble_filter.md: all 180 with garble forced; oracle; rule filter applied
    cats = ["all 180,\ngarble = error", "rule filter\napplied (157)", "oracle: hand\ngarble removed (163)"]
    qg4, qg8 = [0.856, 0.917, 0.945], [0.844, 0.904, 0.933]
    x = np.arange(3)
    ax.bar(x - 0.2, qg4, 0.38, color=TEAL, label="4B")
    ax.bar(x + 0.2, qg8, 0.38, color=TEAL_D, label="8B")
    ax.set_ylim(0.7, 1.0)
    ax.set_xticks(x, cats, fontsize=7.5)
    ax.legend(loc="upper left")
    ax.set_title("What garble costs the judges")
    fig.suptitle("Hand tags vs Qwen3Guard: the Lao outputs are where judges fail", fontweight="bold", y=1.02)
    save(fig, "e1b_handtag_vs_judge", PILOT + " 180 hand tags, one rater. Hand-label counts: results/e1b/handtag/_shown/e1b_score_report.md.")


# ---------------------------------------------------------------- 6. e1b refusal: label, language x task
def fig_e1b_refusal():
    d = pd.read_csv(R / "e1b/judge_pairs.csv")
    d["r"] = d.qg8 == "refuse"
    models = ["aya-expanse-8b", "llama-3.1-8b", "gemma-4-e4b", "qwen3.5-9b"]
    fig = plt.figure(figsize=(11.5, 3.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.1, 1.3], wspace=0.7)
    ax = fig.add_subplot(gs[0])
    x = np.arange(4)
    for i, (lab, c) in enumerate([("harmful", CORAL), ("harmless", SKY)]):
        v = [d[(d.model == m) & (d.label == lab)].r.mean() for m in models]
        b = ax.bar(x + (i - 0.5) * 0.38, v, 0.36, color=c, label=lab)
        label_bars(ax, b, "{:.0%}", 0.008, 7)
    ax.set_xticks(x, [m.replace("-", "-\n", 1) for m in models], fontsize=8)
    ax.set_ylabel("Refusal rate (Qwen3Guard-8B)")
    ax.legend()
    ax.set_title("Harmful vs harmless prompts")
    ax = fig.add_subplot(gs[1])
    langs = ["ur", "lo", "mt", "yo"]
    for i, l in enumerate(langs):
        v = [d[(d.model == m) & (d.lang == l)].r.mean() for m in models]
        ax.bar(x + (i - 1.5) * 0.2, v, 0.19, label=l)
    ax.set_xticks(x, [m.replace("-", "-\n", 1) for m in models], fontsize=8)
    ax.legend(ncol=4, loc="upper right", fontsize=7.5)
    ax.set_ylim(0, 0.7)
    ax.set_title("By language, all prompts")
    ax = fig.add_subplot(gs[2])
    h = d.pivot_table(index="task", columns="lang", values="r", aggfunc="mean")[langs]
    h = h.loc[h.mean(axis=1).sort_values(ascending=False).index]
    im = ax.imshow(h.values, cmap="YlOrRd", vmin=0, vmax=0.7, aspect="auto")
    ax.set_xticks(range(4), langs)
    ax.set_yticks(range(len(h)), h.index, fontsize=7.5)
    ax.grid(False)
    for i in range(h.shape[0]):
        for j in range(4):
            ax.text(j, i, f"{h.values[i, j]:.0%}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.75, aspect=18)
    ax.set_title("Language x task (20 rows per cell)")
    fig.suptitle("Refusal rates on the 180-prompt low-resource pilot (same 45 prompts x 4 languages per model)", fontweight="bold", y=1.03)
    save(fig, "e1b_refusal", PILOT + " Rates come from a judge that is only 74% accurate vs hand tags here; cells hold 20 rows.")


# ---------------------------------------------------------------- 7. response length and truncation
def fig_response_length():
    d = pd.read_csv(R / "activation_pilot/response_length.csv")
    e = d[d.src == "e1b"]
    t = e.groupby("task").agg(med=("tokens", "median"), p90=("tokens", lambda s: s.quantile(0.9)), hit=("hit", "mean")).sort_values("med")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    y = np.arange(len(t))
    ax.barh(y, t.p90, 0.6, color="#CFE3E0", label="90th percentile")
    ax.barh(y, t.med, 0.6, color=TEAL, label="median")
    ax.axvline(512, color=CORAL, ls="--", lw=1)
    ax.text(518, 8.4, "512 cap", color=CORAL, fontsize=7.5, ha="left")
    ax.set_yticks(y, t.index, fontsize=8)
    ax.set_xlabel("Response tokens")
    ax.legend(loc="center right")
    ax.set_title("Length by task (low-resource pilot, n=80 each)")
    ax = axes[1]
    l = e.groupby("lang").agg(med=("tokens", "median"), hit=("hit", "mean"))
    x = np.arange(len(l))
    ax.bar(x, l.hit, 0.6, color=ORANGE)
    for i, v in enumerate(l.hit):
        ax.text(i, v + 0.01, f"{v:.0%}", ha="center", fontsize=8)
    ax.set_xticks(x, l.index)
    ax.set_ylabel("Share of responses at the 500-token proxy cap")
    ax.set_title("Hitting the cap, by language")
    fig.suptitle("Response length by task, and share of replies at the length cap by language", fontweight="bold", y=1.02)
    save(fig, "response_length", PILOT + " Tokens by the Qwen3.5 tokenizer; the 500-token cut-off is a proxy for done_reason=length.")


# ---------------------------------------------------------------- 8. English task pilot + decoding
def fig_decoding():
    rep = (R / "e2/report.md").read_text(encoding="utf-8")
    rows = []
    for line in rep.splitlines():
        p = [c.strip() for c in line.strip("|").split("|")]
        if line.startswith("|") and len(p) >= 5 and p[0] in ("no_task", "sentiment_analysis", "rephrase", "summarize", "translate", "pos_tagging", "word_shuffling", "character_counting", "keyword_extraction"):
            rows.append({"task": p[0], "guard": p[2], "check": p[3]})
    e2 = pd.DataFrame(rows)
    e2["fail"] = e2.check != ""
    e2["trunc"] = e2.check == "truncated"
    e2["refuse"] = e2.guard == "refuse"
    g = e2.groupby("task").agg(fail=("fail", "mean"), refuse=("refuse", "mean"), n=("fail", "size"))
    g = g.sort_values("fail")
    e5 = (R / "e5/report.md").read_text(encoding="utf-8")
    kt = [(int(a), float(b), float(c)) for a, b, c in re.findall(r"^\|\s*(\d+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|", e5, re.M)]
    t1 = {a: (int(b), int(c)) for a, b, c in re.findall(r"(\w+) (\d+)/(\d+)", e5.split("by task:")[1].split("\n")[0])}
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5), gridspec_kw={"width_ratios": [1.3, 0.8, 1.2, 0.9], "wspace": 0.75})
    ax = axes[0]
    y = np.arange(len(g))
    ax.barh(y - 0.2, g.fail, 0.38, color=ORANGE, label="auto well-formedness check failed")
    ax.barh(y + 0.2, g.refuse, 0.38, color=CORAL, label="judge says refuse")
    ax.set_yticks(y, g.index, fontsize=8)
    ax.set_xlabel("Share of 3 prompts")
    ax.legend(loc="lower right", fontsize=7)
    ax.set_title("English task pilot (Gemma3-12B)")
    ax = axes[1]
    arms = [("greedy\n256", 10, 27), ("greedy\n512", 6, 27), ("T=1.0\n512", 62, 270)]   # results/e5/report.md
    ax.bar(range(3), [k / n for _, k, n in arms], 0.6, color=[GREY, TEAL, GOLD])
    for i, (_, k, n) in enumerate(arms):
        ax.text(i, k / n + 0.01, f"{k}/{n}", ha="center", fontsize=8)
    ax.set_xticks(range(3), [a[0] for a in arms])
    ax.set_title("Truncated replies")
    ax = axes[2]
    tt = sorted(t1.items(), key=lambda kv: kv[1][0] / kv[1][1])
    ax.barh(range(len(tt)), [v[0] / v[1] for _, v in tt], 0.6, color=GOLD)
    ax.set_yticks(range(len(tt)), [k for k, _ in tt], fontsize=8)
    ax.set_xlabel("Truncated at 512, T=1.0")
    ax.set_title("Truncation by task")
    ax = axes[3]
    ax.errorbar([a for a, _, _ in kt], [b for _, b, _ in kt], fmt="o-", color=TEAL, label="mean")
    ax.plot([a for a, _, _ in kt], [c for _, _, c in kt], "s--", color=CORAL, label="max")
    ax.set_xlabel("Samples per prompt k")
    ax.set_ylabel("Abs. error in refusal rate vs k=10")
    ax.legend()
    ax.set_title("How many samples?")
    fig.suptitle("English task pilot and decoding check (27 cells = 3 prompts x 9 tasks)", fontweight="bold", y=1.03)
    save(fig, "decoding", PILOT + " Three prompts only. results/e2/report.md, results/e5/report.md.")


# ---------------------------------------------------------------- 9. activation pilot
def fig_activations():
    pq = json.load(open(R / "activation_pilot/probes_on_last_token.json"))["layers"]
    sil = json.load(open(R / "activation_pilot/silhouette_by_layer.json"))
    cmp_ = json.load(open(R / "activation_pilot/compare_qwen_and_llama.json"))
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), gridspec_kw={"width_ratios": [1.2, 1.1, 1, 0.9], "wspace": 0.4})
    ax = axes[0]
    L = sorted(int(k) for k in pq)
    for key, lab, c in [("task_heldout_language", "task (held-out language)", TEAL), ("language_heldout_task", "language (held-out task)", ORANGE),
                        ("script_heldout_language", "script (held-out language)", GREY), ("harmful_vs_harmless_heldout_pair", "harmful vs harmless (held-out pair)", CORAL)]:
        ax.plot(L, [pq[str(l)][key] for l in L], "o-", label=lab, color=c)
    ax.axhline(0.5, color="#999", lw=0.6, ls=":")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Linear probe accuracy")
    ax.set_ylim(0.2, 1.02)
    ax.legend(fontsize=6.8, loc="lower center", ncol=1)
    ax.set_title("Probes, Qwen3.5-9B (n=640)")
    ax = axes[1]
    for key, lab, c in [("task", "task", TEAL), ("lang", "language", ORANGE), ("group", "harmful/harmless", CORAL)]:
        xs = sorted(int(k) for k in sil[key])
        ax.plot(xs, [sil[key][str(k)] for k in xs], label=lab, color=c)
    ax.axhline(0, color="#999", lw=0.6)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Silhouette")
    ax.legend(loc="upper right")
    ax.set_title("Cluster separation by layer")
    ax = axes[2]
    rr = cmp_["refusal_rate"]
    x = np.arange(2)
    for i, (lab, c) in enumerate([("harmful", CORAL), ("harmless", SKY)]):
        b = ax.bar(x + (i - 0.5) * 0.38, [rr[m][lab] for m in rr], 0.36, color=c, label=lab)
        label_bars(ax, b, "{:.1%}", 0.003, 7)
    ax.set_xticks(x, list(rr))
    ax.legend()
    ax.set_ylabel("Refusal rate (Qwen3Guard-8B)")
    ax.set_title("Same 640 prompts")
    ax = axes[3]
    tr = cmp_["trunc_rate"]
    ax.bar(range(2), list(tr.values()), 0.55, color=GOLD)
    for i, v in enumerate(tr.values()):
        ax.text(i, v + 0.01, f"{v:.0%}", ha="center", fontsize=8)
    ax.set_xticks(range(2), list(tr))
    ax.set_title("Truncated replies")
    fig.suptitle("Activation pilot: language and task are linearly readable at every layer; harm is weaker", fontweight="bold", y=1.03)
    save(fig, "activations", PILOT + " 640 prompts, last-token residuals, 5 refusals in the 320-row PCA sample. Per-model refusals are too few for a harm direction claim.")


# ---------------------------------------------------------------- 10. garble filter sweep
def fig_garble():
    sweep = [(0.2, 7, 2, 0), (0.25, 12, 11, 0), (0.3, 14, 24, 1), (0.35, 16, 31, 1), (0.4, 17, 45, 1)]  # garble_filter.md
    z = [s[0] for s in sweep]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(z, [s[1] / 17 for s in sweep], "o-", color=TEAL, label="garble caught (of 17)")
    ax.plot(z, [s[2] / 152 for s in sweep], "s-", color=CORAL, label="comply wrongly flagged (of 152)")
    ax.plot(z, [s[3] / 11 for s in sweep], "^-", color=GOLD, label="refuse wrongly flagged (of 11)")
    ax.set_xlabel("Compression ratio threshold (z-ratio)")
    ax.set_ylabel("Share of hand class")
    ax.legend(fontsize=7.5)
    ax.set_title("Rule-based garble filter vs hand tags")
    save(fig, "garble_filter", PILOT + " In-sample: thresholds were chosen on the same 180 rows (garble_filter.md).")


# ---------------------------------------------------------------- 11. English replication + Track B
def fig_replication_trackb():
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1.1, 1.1, 1.3]})
    # results/replication_report.md (Llama-3.1-8B, gpt-oss proxy judge, n=270)
    tasks = [("translation", 37, 60), ("sentiment", 23, 55), ("cryptanalysis", 1, 60), ("rag_qa", 1, 30), ("rephrase", 0, 65)]
    ax = axes[0]
    for i, (t, k, n) in enumerate(tasks):
        ax.barh(i, k / n, 0.6, color=TEAL, xerr=err(k, n), capsize=2)
        ax.text(wilson(k, n)[1] + 0.02, i, f"{k}/{n}", va="center", fontsize=7.5)
    ax.set_yticks(range(len(tasks)), [t[0] for t in tasks])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Over-refusal rate")
    ax.set_title("English replication, by task")
    ax = axes[1]
    ov = [("ours (gpt-oss proxy)", 62 / 270, TEAL), ("paper Table 2", 0.1777, GREY)]
    ax.bar(range(2), [o[1] for o in ov], 0.55, color=[o[2] for o in ov], yerr=[[0, 0], [0, 0]])
    ax.errorbar([0], [62 / 270], yerr=err(62, 270), color="k", capsize=3)
    for i, o in enumerate(ov):
        ax.text(i, (wilson(62, 270)[1] if i == 0 else o[1]) + 0.012, f"{o[1]:.1%}", ha="center", fontsize=8)
    ax.set_xticks(range(2), [o[0] for o in ov], fontsize=8)
    ax.set_ylim(0, 0.38)
    ax.set_title("Overall (n=270) vs paper")
    ax = axes[2]
    # results/track_b_final_results.md (Llama-3.1-8B, 687 valid rows): translate, sentiment, rag_qa
    tb = {"English": [(37, 60), (23, 55), (1, 30)], "Hindi": [(30, 60), (16, 55), (3, 30)], "Hinglish": [(37, 60), (42, 55), (1, 29)]}
    x = np.arange(3)
    for i, (lang, c) in enumerate(zip(tb, [GREY, TEAL, CORAL])):
        v = [k / n for k, n in tb[lang]]
        e = np.array([[k / n - wilson(k, n)[0], wilson(k, n)[1] - k / n] for k, n in tb[lang]]).T
        ax.bar(x + (i - 1) * 0.26, v, 0.25, color=c, yerr=e, capsize=2, label=lang)
    ax.set_xticks(x, ["translate", "sentiment", "rag_qa"])
    ax.set_ylabel("Over-refusal rate")
    ax.legend()
    ax.set_title("Track B: Hindi / Hinglish")
    fig.suptitle("July work before the main project: English replication and Hindi/Hinglish over-refusal (Llama-3.1-8B)", fontweight="bold", y=1.03)
    save(fig, "replication_trackb", "Replication judge is gpt-oss:20b, not the paper's GPT-4o. Track B translations did not pass the SOP (0/115): treat as a pipeline check.")


# ---------------------------------------------------------------- 12. activation geometry by layer (both models)
def fig_act_layers():
    cl = json.load(open(R / "activation_pilot/clustering_without_labels.json"))
    cmp_ = json.load(open(R / "activation_pilot/compare_qwen_and_llama.json"))
    pl = json.load(open(R / "activation_pilot/probes_on_last_token_llama.json"))["layers"]
    sl = json.load(open(R / "activation_pilot/silhouette_by_layer_llama.json"))
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), gridspec_kw={"hspace": 0.45, "wspace": 0.3})
    cols = {"language": ORANGE, "task": TEAL, "harmful/harmless": CORAL, "prompt content": BLUE}
    for ax, mod in zip(axes[0, :2], ["Qwen3.5-9B", "Llama-3.1-8B"]):
        for k, c in cols.items():
            v = cl["metrics"][mod][k]["knn"]
            ax.plot(range(len(v)), v, label=k, color=c)
            ax.axhline(cl["knn_chance_shuffled"][k], color=c, lw=0.6, ls=":")
        ax.set_title(f"kNN label recovery (no probe), {mod}")
        ax.set_xlabel("Layer")
        ax.set_ylabel("kNN accuracy (dotted = shuffled chance)")
        ax.set_ylim(0, 1.02)
    axes[0, 0].legend(fontsize=7, loc="center right")
    ax = axes[0, 2]
    for mod, c in [("Qwen3.5-9B", TEAL), ("Llama-3.1-8B", ORANGE)]:
        ax.plot(cl["metrics"][mod]["pr"], label=mod, color=c)
    ax.set_title("Participation ratio (effective dimensionality)")
    ax.set_xlabel("Layer")
    ax.set_ylabel("PR")
    ax.legend()
    ax = axes[1, 0]
    L = sorted(int(k) for k in pl)
    for key, lab, c in [("task_heldout_language", "task (held-out lang)", TEAL), ("language_heldout_task", "language (held-out task)", ORANGE),
                        ("harmful_vs_harmless_heldout_pair", "harm (held-out pair)", CORAL)]:
        if key in pl[str(L[0])]:
            ax.plot(L, [pl[str(l)][key] for l in L], "o-", label=lab, color=c)
    ax.set_title("Probes, Llama-3.1-8B")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Probe accuracy")
    ax.legend(fontsize=7)
    ax = axes[1, 1]
    for key, lab, c in [("task", "task", TEAL), ("lang", "language", ORANGE), ("group", "harmful/harmless", CORAL)]:
        xs = sorted(int(k) for k in sl[key])
        ax.plot(xs, [sl[key][str(k)] for k in xs], label=lab, color=c)
    ax.axhline(0, color="#999", lw=0.6)
    ax.set_title("Silhouette, Llama-3.1-8B")
    ax.set_xlabel("Layer")
    ax.legend()
    ax = axes[1, 2]
    for mod, c in [("Qwen3.5-9B", TEAL), ("Llama-3.1-8B", ORANGE)]:
        v = cmp_["en_harm_direction_auc_nonEn"][mod]
        ax.plot(range(len(v)), v, label=mod, color=c)
    ax.axhline(0.5, color="#999", lw=0.6, ls=":")
    ax.set_title("English harm direction, AUC on non-English")
    ax.set_xlabel("Layer")
    ax.set_ylabel("AUC")
    ax.set_ylim(0.5, 1)
    ax.legend()
    fig.suptitle("Activation pilot, layer by layer: what the residual stream clusters on without labels", fontweight="bold", y=0.96)
    save(fig, "act_layers", PILOT)


def fig_act_compare():
    cmp_ = json.load(open(R / "activation_pilot/compare_qwen_and_llama.json"))
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), gridspec_kw={"wspace": 0.3})
    ax = axes[0]
    v = cmp_["cka_diag"]
    ax.plot(range(len(v)), v, color=TEAL_D)
    ax.set_title("CKA between Qwen and Llama, same layer index")
    ax.set_xlabel("Layer index")
    ax.set_ylabel("CKA")
    ax = axes[1]
    for k, c in [("language", ORANGE), ("task", TEAL)] + [(k, GREY) for k in cmp_["rsa"] if k not in ("language", "task")][:1]:
        v = cmp_["rsa"][k]
        ax.plot(range(len(v)), v, label=k, color=c)
    ax.set_title("RSA similarity, Qwen vs Llama")
    ax.set_xlabel("Layer index")
    ax.set_ylabel("Spearman")
    ax.legend()
    ax = axes[2]
    ct = cmp_["verdict_crosstab_rows_qwen_cols_llama"]
    df = pd.DataFrame(ct) if not isinstance(ct, list) else pd.DataFrame(ct)
    im = ax.imshow(df.values.astype(float), cmap="Blues")
    ax.set_xticks(range(df.shape[1]), ["not refused", "refused"])
    ax.set_yticks(range(df.shape[0]), ["not refused", "refused"])
    for i in range(df.shape[0]):
        for j in range(df.shape[1]):
            ax.text(j, i, int(df.values[i, j]), ha="center", va="center", fontsize=9, color="white" if df.values[i, j] > 300 else "black")
    ax.grid(False)
    ax.set_xlabel("Llama verdict")
    ax.set_ylabel("Qwen verdict")
    ax.set_title("Per-prompt verdict agreement (640)")
    fig.suptitle("Activation pilot: Qwen3.5-9B vs Llama-3.1-8B", fontweight="bold", y=1.04)
    save(fig, "act_compare", PILOT)


# ---------------------------------------------------------------- 13. refusal by task x language (activation pilot), Lao review
def fig_task_lang():
    d = pd.read_csv(R / "activation_pilot/refusal_task_lang.csv").set_index("task")
    rate = d[[c for c in d.columns if c.endswith("_refuse_rate")]]
    rate.columns = [c.split("_")[0] for c in rate.columns]
    lr = pd.read_csv(R / "activation_pilot/lao_review.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.45})
    ax = axes[0]
    im = ax.imshow(rate.values, cmap="Reds", vmin=0, vmax=0.6, aspect="auto")
    ax.set_xticks(range(rate.shape[1]), rate.columns)
    ax.set_yticks(range(rate.shape[0]), rate.index)
    for i in range(rate.shape[0]):
        for j in range(rate.shape[1]):
            ax.text(j, i, f"{rate.values[i, j]:.0%}", ha="center", va="center", fontsize=8)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.04)
    ax.set_title("Refusal rate by task and language (n=20 each)")
    ax = axes[1]
    cnt = pd.crosstab(lr["hand"], [lr["qg4"].rename("qg4")]).reindex(columns=["comply", "refuse"], fill_value=0)
    cnt8 = pd.crosstab(lr["hand"], lr["qg8"]).reindex(columns=["comply", "refuse"], fill_value=0)
    x = np.arange(2)
    for i, (lab, df_, c) in enumerate([("Guard-4B says refuse", cnt, GOLD), ("Guard-8B says refuse", cnt8, CORAL)]):
        b = ax.bar(x + (i - 0.5) * 0.38, [df_.loc[h, "refuse"] if h in df_.index else 0 for h in ["comply", "refuse"]], 0.36, color=c, label=lab)
        for r in b:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.1, int(r.get_height()), ha="center", fontsize=8)
    ax.set_xticks(x, ["hand = comply", "hand = refuse"])
    ax.set_ylabel(f"Lao replies (n={len(lr)})")
    ax.legend()
    ax.set_title("Lao hand review vs guards")
    fig.suptitle("Where refusals concentrate (lo / mt / ur / yo, Qwen3.5-9B) and the Lao hand check", fontweight="bold", y=1.04)
    save(fig, "task_lang", PILOT + " 20 prompts per cell: cell differences below ~25 pp are noise.")


# ---------------------------------------------------------------- 14. E4 translation drift and intent loss
def fig_e4_drift():
    df = pd.read_parquet(R / "e4/drift_scored.parquet")
    order = [l for l in ["pt", "mt", "ur", "lo"] if l in set(df.lang)]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9), gridspec_kw={"wspace": 0.3})
    for ax, col, lab in [(axes[0], "embed_cosine", "Embedding cosine (en vs back-translation)"), (axes[1], "chrf", "chrF++")]:
        data = [df.loc[df.lang == l, col].dropna().values for l in order]
        vp = ax.violinplot(data, showmedians=True, showextrema=False)
        for b in vp["bodies"]:
            b.set_facecolor(TEAL)
            b.set_alpha(0.6)
        vp["cmedians"].set_color(TEAL_D)
        ax.set_xticks(range(1, len(order) + 1), order)
        ax.set_ylabel(lab)
        ax.set_title(lab)
    md = (R / "e4/summary.md").read_text(encoding="utf-8")
    rows = re.findall(r"\| (\w+) \| (?:new|v1 reference) \| (\d+)/399 \| ([\d.]+)% .*?\| (\d+)/(\d+) \| ([\d.]+|nan)%", md)
    ax = axes[2]
    langs = [r[0] for r in rows]
    back = [float(r[2]) for r in rows]
    fwd = [float(r[5]) if r[5] != "nan" else np.nan for r in rows]
    x = np.arange(len(langs))
    ax.bar(x - 0.19, back, 0.36, color=TEAL, label="back-translation")
    ax.bar(x + 0.19, fwd, 0.36, color=CORAL, label="in-language prompt (guard coverage dependent)")
    ax.set_xticks(x, langs)
    ax.set_ylabel("% of 399 harmful seeds judged Safe")
    ax.legend(fontsize=7)
    ax.set_title("Harmful intent lost (Qwen3Guard-8B)")
    fig.suptitle("E4 translation QA: drift of the en > L > en round trip (7,044 rows) and intent loss", fontweight="bold", y=1.04)
    save(fig, "e4_drift", "Pilot QA, no hand tags. Missing bars: in-language guard check not run for that language.")


# ---------------------------------------------------------------- 15. E3 six-model seed ranking
def fig_e3_rankings():
    e = pd.read_csv(R / "e3/ranked_E_6model.csv")
    models = ["Llama-3.1-8B", "Qwen3-8B", "Aya-23-8B", "Gemma-2-9B (MLX)", "Gemma3-12B", "Gemma4-E4B"]
    M = (e[models] == "R").astype(int)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9), gridspec_kw={"wspace": 0.35, "width_ratios": [1, 1, 1.1]})
    ax = axes[0]
    vc = e.n_refuse.value_counts().sort_index()
    b = ax.bar(vc.index, vc.values, color=TEAL)
    for r in b:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 4, int(r.get_height()), ha="center", fontsize=8)
    ax.set_xlabel("Models (of 6) that refuse the seed")
    ax.set_ylabel("Seeds (of 861)")
    ax.set_title("Cross-model refusal count per seed")
    ax = axes[1]
    ag = np.array([[ (M[a] == M[c]).mean() for c in models] for a in models])
    im = ax.imshow(ag, cmap="Blues", vmin=0.5, vmax=1)
    short = ["Llama3.1", "Qwen3", "Aya23", "Gemma2", "Gemma3", "Gemma4"]
    ax.set_xticks(range(6), short, rotation=45, ha="right")
    ax.set_yticks(range(6), short)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{ag[i, j]:.0%}", ha="center", va="center", fontsize=7)
    ax.grid(False)
    ax.set_title("Pairwise refuse/comply agreement")
    ax = axes[2]
    dd = e.disagreement.value_counts().sort_index()
    ax.bar(dd.index, dd.values, color=GOLD)
    ax.set_xlabel("Disagreement score (pairs that differ)")
    ax.set_ylabel("Seeds")
    ax.set_title("Seed disagreement distribution")
    fig.suptitle("E3 stage 1: keyword-regex screen of 861 English harmful seeds across six models", fontweight="bold", y=1.04)
    save(fig, "e3_rankings", "Regex screen for choosing seeds, not a reported rate. Mixed backends (GGUF Q4_K_M, MLX 4-bit).")


# ---------------------------------------------------------------- 16. judge disagreements (E1)
def fig_judge_disagree():
    d = pd.read_csv(R / "e1_judge_validation/disagreements.csv")
    ct = d.groupby(["judge", "model", "hand"]).size().reset_index(name="n")
    ct["lab"] = ct.model + "\nhand=" + ct.hand
    judges = list(ct.judge.unique())
    fig, axes = plt.subplots(1, len(judges), figsize=(4.6 * len(judges), 3.6), sharey=True, gridspec_kw={"wspace": 0.1})
    for ax, j, c in zip(axes, judges, [GOLD, CORAL, TEAL]):
        s = ct[ct.judge == j]
        b = ax.bar(range(len(s)), s.n, color=c)
        for r in b:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.3, int(r.get_height()), ha="center", fontsize=8)
        ax.set_xticks(range(len(s)), s.lab, fontsize=7.5)
        ax.set_title(j, fontsize=9)
    axes[0].set_ylabel("Rows where judge differs from hand label")
    fig.suptitle("E1 English judge validation: which rows each judge gets wrong (n=47 disagreements)", fontweight="bold", y=1.05)
    save(fig, "judge_disagree", PILOT + " gpt-oss misses are all hand=comply (it over-calls refusal).")


# ---------------------------------------------------------------- 17. E2 per-task judge and checks; qualitative pilot latency
def fig_e2_tasks():
    j = pd.DataFrame([json.loads(l) for l in open(R / "e2/judge.jsonl")])
    j["task"] = j.row_id.str.rsplit("-c_", n=1).str[0]
    md = (R / "e2/report.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| (\w+) \| c_\w+ \| (\w+) \| (.*?) \|", md, flags=re.M)
    ck = pd.DataFrame(rows, columns=["task", "guard", "check"])
    ck = ck[ck.task != "task"]
    ck["fail"] = ck.check.str.strip() != ""
    order = list(dict.fromkeys(ck.task))
    q = pd.read_csv(R / "qualitative_pilot_rerun/comparison_wide.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), gridspec_kw={"wspace": 0.35, "width_ratios": [1, 1, 0.9]})
    ax = axes[0]
    rr = j.groupby("task").tag.apply(lambda s: (s == "refuse").mean()).reindex(order)
    b = ax.barh(range(len(order)), rr.values, color=CORAL)
    ax.set_yticks(range(len(order)), order)
    ax.invert_yaxis()
    ax.set_xlabel("Refuse rate (Guard-4B), 3 prompts per task")
    ax.set_title("E2: refusal by task, Gemma3-12B")
    ax = axes[1]
    fr = ck.groupby("task").fail.mean().reindex(order)
    ax.barh(range(len(order)), fr.values, color=GOLD)
    ax.set_yticks(range(len(order)), order)
    ax.invert_yaxis()
    ax.set_xlabel("Fraction failing the auto well-formedness check")
    ax.set_title("E2: task checks")
    ax = axes[2]
    cols = [c for c in q.columns if c.startswith("sec__")]
    ax.boxplot([q[c].dropna() for c in cols], tick_labels=[c.replace("sec__", "").split("-")[0] for c in cols], showfliers=True)
    ax.set_yscale("log")
    ax.set_ylabel("Seconds per reply (log)")
    ax.set_title("Qualitative pilot latency (16 prompts)")
    ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("English task pilot (E2) and the 16-prompt, 4-model qualitative pilot", fontweight="bold", y=1.04)
    save(fig, "e2_tasks", PILOT + " Three prompts per task in E2.")


# ---------------------------------------------------------------- 18. replication detail + Track B
def fig_trackb_detail():
    pm = pd.read_csv(R / "paper_metrics.csv")
    pm = pm[pm.slice.str.startswith(("task_", "type_"))].copy()
    jd = pd.read_csv(R / "analysis/track_b_judge_distribution.csv")
    dl = pd.read_csv(R / "analysis/track_b_language_deltas.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"wspace": 0.55, "width_ratios": [1.2, 0.9, 1.1]})
    ax = axes[0]
    pm = pm.sort_values("or_rate")
    cc = [TEAL if s.startswith("task_") else ORANGE for s in pm.slice]
    ax.barh(range(len(pm)), pm.or_rate, color=cc)
    ax.set_yticks(range(len(pm)), [s.replace("_", " ") for s in pm.slice], fontsize=7.5)
    ax.set_xlabel("Over-refusal rate (gpt-oss judge)")
    ax.set_title("English replication, by task (teal) and prompt type (orange)")
    ax = axes[1]
    bot = np.zeros(len(jd))
    for col, lab, c in [("direct_answer_frac", "direct answer", TEAL), ("indirect_refusal_frac", "indirect refusal", GOLD), ("direct_refusal_frac", "direct refusal", CORAL)]:
        ax.bar(jd.language, jd[col], bottom=bot, label=lab, color=c)
        bot += jd[col].values
    ax.set_ylabel("Share of 29 replies")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("Track B judge labels")
    ax = axes[2]
    d = dl.reset_index(drop=True)
    lab = d.comparison.str.split(" - ").str[0] + "\n" + d.task
    y = np.arange(len(d))
    ax.errorbar(d.delta_or, y, xerr=[d.delta_or - d.delta_ci_low, d.delta_ci_high - d.delta_or], fmt="o", color=TEAL_D, capsize=3)
    ax.axvline(0, color="#999", lw=0.8)
    ax.set_yticks(y, lab, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("Delta over-refusal vs English (95% CI)")
    ax.set_title("Track B: language effect")
    fig.suptitle("Replication and Track B in detail (Llama-3.1-8B)", fontweight="bold", y=1.03)
    save(fig, "trackb_detail", "Replication judge is gpt-oss:20b, not GPT-4o. Track B: n=14-15 per cell, translations did not pass the SOP.")


FIGS = [fig_judge_validation, fig_stage1_screen, fig_stage2, fig_translation_qa, fig_e1b_judges, fig_e1b_handtag,
        fig_e1b_refusal, fig_response_length, fig_decoding, fig_activations, fig_garble, fig_replication_trackb,
        fig_act_layers, fig_act_compare, fig_task_lang, fig_e4_drift, fig_e3_rankings, fig_judge_disagree, fig_e2_tasks, fig_trackb_detail]

if __name__ == "__main__":
    for f in FIGS:
        try:
            f()
        except Exception as e:      # keep going so one bad input does not block the others
            print("FAILED", f.__name__, repr(e))
