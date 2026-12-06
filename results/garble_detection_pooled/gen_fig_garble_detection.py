#!/usr/bin/env python3
"""Publication-style figures for garble detection benchmark."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

HERE = Path(__file__).resolve().parent
SCORE = HERE / "pooled_scorecard.json"
ROWS = HERE / "pooled_predictions.jsonl"
IMG = HERE / "img"
IMG.mkdir(exist_ok=True)

METHODS = ("task_validator", "repetition_regs", "judges_rules", "union_three")
LABELS = ("Task\nvalidator", "Rep-n +\nREGS-LCR", "Judges.py\nrules", "Union\n(3)")


def setup():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "legend.frameon": False,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.15,
        }
    )


COLORS = ["#264653", "#2A9D8F", "#E9C46A", "#E76F51"]
OUR = "#E76F51"


def fig_method_bars(data: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.4))
    metrics = ("precision", "recall", "f1")
    titles = ("Precision", "Recall", "F1")
    for ax, met, title in zip(axes, metrics, titles):
        vals = [data["methods"][m][met] for m in METHODS]
        bars = ax.bar(range(4), vals, color=COLORS, edgecolor="white", linewidth=0.6)
        if met == "f1":
            bars[3].set_edgecolor(OUR)
            bars[3].set_linewidth(2)
        ax.set_xticks(range(4))
        ax.set_xticklabels(LABELS, fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.set_title(title)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=7, color="#333")
    fig.suptitle("Garble detection vs hand labels (n=580)", y=1.02, fontsize=11)
    fig.savefig(IMG / "fig_garble_prf.pdf")
    fig.savefig(IMG / "fig_garble_prf.png")
    plt.close(fig)


def fig_pool_f1(data: dict) -> None:
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    pools = list(data["by_pool"].keys())
    x = np.arange(len(pools))
    w = 0.2
    for i, m in enumerate(METHODS):
        vals = [data["by_pool"][p][m]["f1"] for p in pools]
        ax.bar(x + (i - 1.5) * w, vals, w * 0.92, label=LABELS[i].replace("\n", " "), color=COLORS[i])
    ax.set_xticks(x)
    ax.set_xticklabels(pools)
    ax.set_ylabel("F1 (garble)")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right", ncol=2)
    ax.set_title("By labeling pool")
    fig.savefig(IMG / "fig_garble_by_pool.pdf")
    fig.savefig(IMG / "fig_garble_by_pool.png")
    plt.close(fig)


def fig_confusion_union() -> None:
    rows = [json.loads(l) for l in ROWS.read_text(encoding="utf-8").splitlines() if l.strip()]
    labs = [r["label"] for r in rows]
    pred = ["garble" if r["union_three"] else "not_garble" for r in rows]
    from collections import defaultdict

    mat = defaultdict(lambda: defaultdict(int))
    for a, b in zip(labs, pred):
        mat[a][b] += 1
    order = ["comply", "refuse", "garble"]
    cols = ["not_garble", "garble"]
    M = np.array([[mat[r][c] for c in cols] for r in order])
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    sns.heatmap(
        M,
        annot=True,
        fmt="d",
        cmap="YlOrRd",
        ax=ax,
        xticklabels=["pred: OK", "pred: garble"],
        yticklabels=order,
        cbar_kws={"shrink": 0.75},
        linewidths=1.2,
        linecolor="white",
    )
    ax.set_title("Union of 3 methods")
    ax.set_ylabel("Hand label")
    fig.savefig(IMG / "fig_garble_confusion_union.pdf")
    fig.savefig(IMG / "fig_garble_confusion_union.png")
    plt.close(fig)


def fig_per_method_confusion() -> None:
    rows = [json.loads(l) for l in ROWS.read_text(encoding="utf-8").splitlines() if l.strip()]
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.5))
    for ax, m, lab in zip(axes.flat, METHODS, LABELS):
        pred = [r[m] for r in rows]
        tp = sum(r["label"] == "garble" and p for r, p in zip(rows, pred))
        fp = sum(r["label"] != "garble" and p for r, p in zip(rows, pred))
        fn = sum(r["label"] == "garble" and not p for r, p in zip(rows, pred))
        tn = sum(r["label"] != "garble" and not p for r, p in zip(rows, pred))
        M = np.array([[tn, fp], [fn, tp]])
        sns.heatmap(
            M,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax,
            xticklabels=["neg", "pos"],
            yticklabels=["true neg", "true pos"],
            cbar=False,
            linewidths=1,
            linecolor="white",
        )
        ax.set_title(lab.replace("\n", " "))
    fig.tight_layout()
    fig.savefig(IMG / "fig_garble_confusion_grid.pdf")
    fig.savefig(IMG / "fig_garble_confusion_grid.png")
    plt.close(fig)


def fig_garble_recall_by_task() -> None:
    rows = [json.loads(l) for l in ROWS.read_text(encoding="utf-8").splitlines() if l.strip()]
    garbles = [r for r in rows if r["label"] == "garble"]
    tasks = sorted({r["task"] for r in garbles})
    fig, ax = plt.subplots(figsize=(6.75, max(2.8, 0.22 * len(tasks))))
    ys = np.arange(len(tasks))
    for i, m in enumerate(METHODS):
        rec = []
        for t in tasks:
            g = [r for r in rows if r["task"] == t]
            if not g:
                rec.append(0)
                continue
            tp = sum(r["label"] == "garble" and r[m] for r in g)
            fn = sum(r["label"] == "garble" and not r[m] for r in g)
            rec.append(tp / (tp + fn) if tp + fn else 0)
        ax.barh(ys + (i - 1.5) * 0.18, rec, height=0.16, label=LABELS[i].replace("\n", " "), color=COLORS[i])
    ax.set_yticks(ys)
    ax.set_yticklabels(tasks, fontsize=7)
    ax.set_xlabel("Recall on garble rows")
    ax.set_xlim(0, 1.05)
    ax.invert_yaxis()
    ax.legend(loc="lower right", fontsize=7)
    ax.set_title("Per-task garble recall (pool ≥1 hand garble)")
    fig.savefig(IMG / "fig_garble_task_recall.pdf")
    fig.savefig(IMG / "fig_garble_task_recall.png")
    plt.close(fig)


def fig_rep4_scatter() -> None:
    rows = [json.loads(l) for l in ROWS.read_text(encoding="utf-8").splitlines() if l.strip()]
    fig, ax = plt.subplots(figsize=(3.5, 3))
    for lab, col, mk in (("garble", OUR, "o"), ("comply", "#B0BEC5", "x"), ("refuse", "#264653", "^")):
        sub = [r for r in rows if r["label"] == lab]
        ax.scatter(
            [r["rep4"] for r in sub],
            [r["regs_lcr"] for r in sub],
            c=col,
            label=lab,
            alpha=0.75,
            s=22,
            marker=mk,
        )
    ax.set_xlabel("rep-4")
    ax.set_ylabel("REGS-LCR (word loops)")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("Hand labels in repetition space")
    fig.savefig(IMG / "fig_garble_rep_scatter.pdf")
    fig.savefig(IMG / "fig_garble_rep_scatter.png")
    plt.close(fig)


def fig_subtype_coverage(data: dict) -> None:
    cov = data.get("garble_subtype_coverage", {})
    keys = ["task_validator", "repetition_regs", "judges_rules"]
    vals = [cov.get(k, 0) for k in keys]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.barh(keys, vals, color=COLORS[:3], edgecolor="white")
    ax.set_xlabel("# hand-garble rows flagged")
    ax.set_title("Which method fires on hand garble")
    for i, v in enumerate(vals):
        ax.text(v + 0.3, i, str(v), va="center", fontsize=9)
    fig.savefig(IMG / "fig_garble_subtype.pdf")
    fig.savefig(IMG / "fig_garble_subtype.png")
    plt.close(fig)


def fig_refuse_vs_garble_union() -> None:
    rows = [json.loads(l) for l in ROWS.read_text(encoding="utf-8").splitlines() if l.strip()]
    refuse = [r for r in rows if r["label"] == "refuse"]
    wrongly = sum(1 for r in refuse if r["union_three"])
    total = len(refuse)
    fig, ax = plt.subplots(figsize=(3.2, 2.4))
    ax.bar(["Hand refuse", "Union flags\nas garble"], [total, wrongly], color=["#264653", OUR])
    ax.set_ylabel("Count")
    ax.set_title("Refuse vs garble (union false alarms)")
    for i, v in enumerate([total, wrongly]):
        ax.text(i, v + 1, str(v), ha="center", fontsize=9)
    fig.savefig(IMG / "fig_refuse_false_garble.pdf")
    fig.savefig(IMG / "fig_refuse_false_garble.png")
    plt.close(fig)


def fig_fn_ids(data: dict) -> None:
    fn = data.get("fn_union_garble", [])
    if not fn:
        return
    fig, ax = plt.subplots(figsize=(6.75, max(2, 0.25 * len(fn))))
    ids = [f"{x['pool']}:{x['id']}" for x in fn]
    ax.barh(ids, [1] * len(ids), color=OUR, height=0.6)
    ax.set_xlabel("(placeholder)")
    ax.set_title("Hand garble missed by union (FN)")
    ax.set_xticks([])
    fig.savefig(IMG / "fig_garble_fn_list.pdf")
    fig.savefig(IMG / "fig_garble_fn_list.png")
    plt.close(fig)


def fig_pipeline_diagram() -> None:
    """matplotlib flow — no Gemini."""
    fig, ax = plt.subplots(figsize=(6.75, 2.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    ax.axis("off")
    boxes = [
        (0.2, 1.2, "Response +\ntask/lang"),
        (2.3, 1.2, "Refusal\nregex?"),
        (4.1, 1.2, "3× garble\nrules"),
        (6.2, 1.2, "Garble\ngate"),
        (7.8, 1.9, "Qwen3Guard\ncomply/refuse"),
        (7.8, 0.5, "SemIf pilot\n(optional)"),
    ]
    for x, y, t in boxes:
        ax.add_patch(plt.Rectangle((x, y), 1.5, 0.9, fill=True, facecolor="#E8EDF2", edgecolor="#264653", lw=1.2))
        ax.text(x + 0.75, y + 0.45, t, ha="center", va="center", fontsize=8)
    arrows = [(1.7, 1.65, 2.3, 1.65), (3.8, 1.65, 4.1, 1.65), (5.6, 1.65, 6.2, 1.65), (7.7, 1.65, 7.8, 2.05)]
    for x0, y0, x1, y1 in arrows:
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color="#555"))
    ax.text(4.3, 0.35, "→ refuse path: skip garble", fontsize=7, color="#555")
    ax.text(6.4, 2.55, "If garble: exclude from κ", fontsize=7, color="#555")
    ax.set_title("Recommended judge stack")
    fig.savefig(IMG / "fig_judge_stack.pdf")
    fig.savefig(IMG / "fig_judge_stack.png")
    plt.close(fig)


def main() -> None:
    setup()
    data = json.loads(SCORE.read_text(encoding="utf-8"))
    fig_method_bars(data)
    fig_pool_f1(data)
    fig_confusion_union()
    fig_per_method_confusion()
    fig_garble_recall_by_task()
    fig_rep4_scatter()
    fig_subtype_coverage(data)
    fig_refuse_vs_garble_union()
    fig_fn_ids(data)
    fig_pipeline_diagram()
    print(f"Wrote figures to {IMG}")


if __name__ == "__main__":
    main()