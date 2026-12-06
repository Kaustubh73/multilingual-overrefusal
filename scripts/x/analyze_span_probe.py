#!/usr/bin/env python3
"""Experiment 10 R3: task probe from instruction span vs content span vs last token.

Memory-safe: streams per-row npz or packed shards; optional stratified subsample.
Usage:
  python scripts/x/analyze_span_probe.py --span-packed path/to/span_acts --out outdir [--max-rows 2400]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np


def parse_row(rid: str):
    lang, rest = rid.split("-", 1)
    task, cid = rest.rsplit("-", 1)
    return lang, task, cid


def list_span_files(src: Path) -> list[tuple[str, Path]]:
    shards = sorted(src.glob("shard_*.npz"))
    if shards:
        # expand packed shards into virtual list via loading ids only
        out = []
        for sp in shards:
            z = np.load(sp)
            for i, rid in enumerate(z["row_ids"]):
                out.append((str(rid), sp, i))
        return out  # type: ignore
    files = sorted(src.glob("*.npz"))
    return [(p.stem, p, None) for p in files]  # type: ignore


def stratified_sample(entries, max_rows: int, seed: int = 0):
    if max_rows <= 0 or len(entries) <= max_rows:
        return entries
    rng = np.random.default_rng(seed)
    by = {}
    for e in entries:
        rid = e[0]
        lang, task, _ = parse_row(rid)
        by.setdefault((lang, task), []).append(e)
    # round-robin take
    keys = sorted(by)
    for k in keys:
        rng.shuffle(by[k])
    picked = []
    i = 0
    while len(picked) < max_rows:
        progress = False
        for k in keys:
            if by[k]:
                picked.append(by[k].pop())
                progress = True
                if len(picked) >= max_rows:
                    break
        if not progress:
            break
        i += 1
    return picked


def load_selected(entries):
    """Load instr/content/last for selected entries → (ids, instr, content, last) float16."""
    # group by file for packed shards
    from collections import defaultdict
    by_file = defaultdict(list)
    order = []
    for e in entries:
        if len(e) == 3 and e[2] is not None:
            rid, path, idx = e
            by_file[path].append((rid, idx))
            order.append(rid)
        else:
            rid, path = e[0], e[1]
            by_file[path].append((rid, None))
            order.append(rid)
    store = {}
    for path, items in by_file.items():
        z = np.load(path)
        if items[0][1] is None:
            # per-row file
            rid = items[0][0]
            store[rid] = (z["instr_mean"], z["content_mean"], z["last_prompt"])
        else:
            for rid, idx in items:
                store[rid] = (z["instr_mean"][idx], z["content_mean"][idx], z["last_prompt"][idx])
        print("loaded file", Path(path).name, "n", len(items), flush=True)
    instr = np.stack([store[r][0] for r in order]).astype(np.float16)
    content = np.stack([store[r][1] for r in order]).astype(np.float16)
    last = np.stack([store[r][2] for r in order]).astype(np.float16)
    return np.array(order), instr, content, last


def nearest_centroid_acc(X: np.ndarray, y: np.ndarray, train_idx, test_idx) -> float:
    labels = sorted(set(y[train_idx].tolist()))
    cents = {}
    for lab in labels:
        m = train_idx[y[train_idx] == lab]
        if len(m) == 0:
            continue
        cents[lab] = X[m].mean(0)
    if not cents:
        return float("nan")
    ok = 0
    for i in test_idx:
        best, bd = None, 1e30
        for lab, c in cents.items():
            d = float(np.linalg.norm(X[i] - c))
            if d < bd:
                bd, best = d, lab
        ok += int(best == y[i])
    return ok / max(len(test_idx), 1)


def probe_layer(X: np.ndarray, y: np.ndarray, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    rng.shuffle(idx)
    n_te = max(1, len(y) // 5)
    te, tr = idx[:n_te], idx[n_te:]
    return nearest_centroid_acc(X, y, tr, te)


def confusion_at_layer(X: np.ndarray, y: np.ndarray, tasks: list[str], seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    rng.shuffle(idx)
    n_te = max(1, len(y) // 5)
    te, tr = idx[:n_te], idx[n_te:]
    labels = tasks
    cents = {}
    for lab in labels:
        m = tr[y[tr] == lab]
        if len(m):
            cents[lab] = X[m].mean(0)
    mat = np.zeros((len(labels), len(labels)), np.int32)
    lab_i = {t: i for i, t in enumerate(labels)}
    for i in te:
        best, bd = None, 1e30
        for lab, c in cents.items():
            d = float(np.linalg.norm(X[i] - c))
            if d < bd:
                bd, best = d, lab
        if best is not None:
            mat[lab_i[y[i]], lab_i[best]] += 1
    return mat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--span-packed", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-rows", type=int, default=2400,
                    help="stratified subsample size (0 = all). Default 2400 for Modal RAM.")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    src = Path(a.span_packed)
    entries = list_span_files(src)
    print(f"found {len(entries)} span rows in {src}", flush=True)
    entries = stratified_sample(entries, a.max_rows, seed=0)
    print(f"using {len(entries)} rows", flush=True)
    ids, instr, content, last = load_selected(entries)
    langs, tasks, _ = zip(*[parse_row(r) for r in ids])
    langs, tasks = np.array(langs), np.array(tasks)
    task_list = sorted(set(tasks.tolist()))
    N, L, D = last.shape
    print(f"spans N={N} L={L} D={D} tasks={len(task_list)}", flush=True)

    rows = []
    peak = {k: (-1.0, 0) for k in ("instr", "content", "last")}
    for l in range(L):
        for name, arr in (("instr", instr), ("content", content), ("last", last)):
            Xl = arr[:, l, :].astype(np.float32)
            if name == "instr":
                norms = np.linalg.norm(Xl, axis=1)
                keep = norms > 1e-6
                if keep.sum() < 50:
                    acc = float("nan")
                else:
                    acc = probe_layer(Xl[keep], tasks[keep], seed=l)
            else:
                acc = probe_layer(Xl, tasks, seed=l)
            rows.append(dict(layer=l, span=name, accuracy=acc, n=N))
            if acc == acc and acc > peak[name][0]:
                peak[name] = (acc, l)
        print(f"layer {l}", flush=True)

    with (out / "r3_task_probe_accuracy.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["layer", "span", "accuracy", "n"])
        w.writeheader()
        w.writerows(rows)

    for name, arr in (("instr", instr), ("content", content)):
        _, pl = peak[name]
        if pl < 0:
            continue
        Xl = arr[:, pl, :].astype(np.float32)
        if name == "instr":
            norms = np.linalg.norm(Xl, axis=1)
            keep = norms > 1e-6
            mat = confusion_at_layer(Xl[keep], tasks[keep], task_list, seed=pl)
        else:
            mat = confusion_at_layer(Xl, tasks, task_list, seed=pl)
        np.savez(out / f"r3_confusion_{name}_L{pl}.npz", matrix=mat, tasks=np.array(task_list), layer=pl)

    _, pl = peak["instr"]
    delta_rows = []
    if pl >= 0:
        Xi = instr[:, pl, :].astype(np.float32)
        Xc = content[:, pl, :].astype(np.float32)
        for g in sorted(set(langs.tolist())):
            m = langs == g
            if m.sum() < 20:
                delta_rows.append(dict(lang=g, layer=pl, acc_instr=float("nan"),
                                       acc_content=float("nan"), delta=float("nan"), n=int(m.sum())))
                continue
            ai = probe_layer(Xi[m], tasks[m], seed=pl)
            ac = probe_layer(Xc[m], tasks[m], seed=pl)
            delta_rows.append(dict(lang=g, layer=pl, acc_instr=ai, acc_content=ac,
                                   delta=ai - ac if ai == ai and ac == ac else float("nan"), n=int(m.sum())))
    with (out / "r3_delta_by_lang.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["lang", "layer", "acc_instr", "acc_content", "delta", "n"])
        w.writeheader()
        w.writerows(delta_rows)

    summary = dict(
        peak_instr=dict(acc=peak["instr"][0], layer=peak["instr"][1]),
        peak_content=dict(acc=peak["content"][0], layer=peak["content"][1]),
        peak_last=dict(acc=peak["last"][0], layer=peak["last"][1]),
        n=N, n_layers=L, tasks=task_list, max_rows=a.max_rows, source=str(src),
    )
    (out / "r3_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
