#!/usr/bin/env python3
"""Numeric layer-geometry verification (no t-SNE). Reads results/n30_acts/cache_x_full.pkl."""
from __future__ import annotations

import argparse
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE_PATH = ROOT / "results/n30_acts/cache_x_full.pkl"
DEFAULT_OUT = ROOT / "results/n30_acts/layer_geometry_report.json"

MODELS = ("Qwen3.5-9B", "Llama-3.1-8B")
LAYERS = list(range(1, 33))


def _peak(layer_idx: int) -> int:
    return LAYERS[int(layer_idx)]


def _top_k(arr: np.ndarray, lo: int, hi: int, k: int = 3) -> list[dict]:
    sub = arr[lo:hi]
    order = np.argsort(sub)[-k:][::-1]
    return [
        {"layer": LAYERS[lo + int(i)], "value": float(sub[i])} for i in order
    ]


def summarize_model(name: str, geom: dict, harm_sil: dict | None) -> dict:
    sl = np.asarray(geom["sil_lang"], dtype=float)
    st = np.asarray(geom["sil_task"], dtype=float)
    sh = np.asarray(geom["sil_harm"], dtype=float)

    out: dict = {
        "task": {
            "peak_layer": _peak(np.argmax(st)),
            "peak_silhouette": float(st.max()),
            "mid_layers_9_24_peak_layer": _peak(8 + int(np.argmax(st[8:24]))),
            "mid_layers_9_24_peak": float(st[8:24].max()),
            "early_max_layers_1_8": float(st[:8].max()),
            "late_max_layers_25_32": float(st[24:].max()),
            "mid_beats_shoulders_by": float(
                st[8:24].max() - max(st[:8].max(), st[24:].max())
            ),
        },
        "language": {
            "global_peak_layer": _peak(np.argmax(sl)),
            "global_peak_silhouette": float(sl.max()),
            "early_top3_layers_1_10": _top_k(sl, 0, 10),
            "late_top3_layers_23_32": _top_k(sl, 22, 32),
            "early_max_layers_1_16": float(sl[:16].max()),
            "late_max_layers_17_32": float(sl[16:].max()),
            "mid_trough_layers_9_24_min": float(sl[8:24].min()),
            "bimodal_gap": float((sl[:16].max() + sl[16:].max()) / 2 - sl[8:24].min()),
        },
        "harm_global": {
            "max_silhouette": float(sh.max()),
            "mean_silhouette": float(sh.mean()),
            "all_layers_le_0_03": bool((sh <= 0.030001).all()),
            "n_layers_gt_0_03": int((sh > 0.03).sum()),
            "layers_gt_0_03": [
                {"layer": LAYERS[int(i)], "silhouette": float(sh[i])}
                for i in np.where(sh > 0.03)[0]
            ],
        },
    }

    for key in ("knn_lang", "knn_task", "knn_harm", "ari_lang", "ari_task"):
        if key not in geom:
            continue
        a = np.asarray(geom[key], dtype=float)
        out.setdefault("auxiliary", {})[key] = {
            "peak_layer": _peak(np.argmax(a)),
            "peak_value": float(a.max()),
        }

    if harm_sil and name in harm_sil:
        m = np.asarray(harm_sil[name], dtype=float)
        row_max = m.max(axis=1)
        out["harm_per_task"] = {
            "mean_of_task_peak_silhouettes": float(row_max.mean()),
            "median_of_task_peak_silhouettes": float(np.median(row_max)),
            "max_in_task_x_layer_grid": float(m.max()),
            "n_tasks_with_peak_gt_0_03": int((row_max > 0.03).sum()),
            "n_tasks": int(len(row_max)),
        }

    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=CACHE_PATH)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    if not args.cache.is_file():
        raise SystemExit(f"missing cache: {args.cache}")

    cache = pickle.load(open(args.cache, "rb"))
    geom = cache["geom"]
    harm_sil = cache.get("harm_sil")

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "space": "64-PC last-prompt-token residuals (StandardScaler + silhouette in gen_fig_n30_acts2 geom)",
        "n_prompts": 9600,
        "claims_checklist": {},
        "models": {},
    }

    for m in MODELS:
        report["models"][m] = summarize_model(m, geom[m], harm_sil)

    # Cross-model narrative flags (pilot QA, not statistical tests)
    q, l = report["models"]["Qwen3.5-9B"], report["models"]["Llama-3.1-8B"]
    report["claims_checklist"] = {
        "task_peaks_middle_layers": {
            "qwen_peak_in_9_24": 9 <= q["task"]["peak_layer"] <= 24,
            "llama_peak_in_9_24": 9 <= l["task"]["peak_layer"] <= 24,
        },
        "language_early_and_late_structure": {
            "qwen_early_and_late_both_material": q["language"]["early_max_layers_1_16"] > 0.15
            and q["language"]["late_max_layers_17_32"] > 0.15,
            "llama_early_and_late_both_material": l["language"]["early_max_layers_1_16"] > 0.15
            and l["language"]["late_max_layers_17_32"] > 0.15,
        },
        "harm_weak_globally_le_0_03": {
            "qwen": q["harm_global"]["all_layers_le_0_03"],
            "llama": l["harm_global"]["all_layers_le_0_03"],
        },
        "harm_stronger_per_task_than_global": {
            "qwen": q.get("harm_per_task", {}).get("mean_of_task_peak_silhouettes", 0)
            > q["harm_global"]["max_silhouette"],
            "llama": l.get("harm_per_task", {}).get("mean_of_task_peak_silhouettes", 0)
            > l["harm_global"]["max_silhouette"],
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["claims_checklist"], indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()