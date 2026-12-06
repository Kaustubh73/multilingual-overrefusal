#!/usr/bin/env python3
"""Paraphrase geometry check: train task probe on original wording, test on paraphrase.

Reads original last_prompt subset + paraphrase packed/acts. For each model and layer:
  - linear probe (sklearn LogisticRegression) accuracy: train original → test paraphrase
  - same-space PCA(2) silhouette / nearest-centroid: do points stay by task or split by wording?

Usage (from repo root, after packing):
  python scripts/x/analyze_paraphrase_probe.py \
    --orig-packed results/modal_n30/n30_llama/acts_packed \
    --para-acts results/paraphrase_probe/para_llama/acts \
    --para-jsonl results/paraphrase_probe/para_llama/pilot.jsonl \
    --out results/paraphrase_probe/report_llama.json
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np


def load_orig(packed_dir: Path, want: set[str]):
    """Accept either acts_packed/ with shards, or a single *_last_prompt.npz subset file."""
    packed_dir = Path(packed_dir)
    single = list(packed_dir.glob("*_last_prompt.npz")) if packed_dir.is_dir() else []
    if packed_dir.is_file() and packed_dir.name.endswith(".npz"):
        single = [packed_dir]
    if len(single) == 1 and not list(packed_dir.glob("shard_*.npz") if packed_dir.is_dir() else []):
        z = np.load(single[0])
        ids = list(z["row_ids"])
        keep = [i for i, r in enumerate(ids) if r in want]
        return [ids[i] for i in keep], z["last_prompt"][keep].astype(np.float32)
    ids, chunks = [], []
    for f in sorted(glob.glob(str(packed_dir / "shard_*.npz"))):
        z = np.load(f)
        rid = list(z["row_ids"])
        keep = [i for i, r in enumerate(rid) if r in want]
        if not keep:
            continue
        ids += [rid[i] for i in keep]
        chunks.append(z["last_prompt"][keep])
    X = np.concatenate(chunks, 0).astype(np.float32)
    return ids, X


def load_para_acts(acts_dir: Path, jsonl: Path):
    """acts_dir may be per-row acts/ or acts_packed/ with shard_*.npz."""
    rows = [json.loads(l) for l in open(jsonl, encoding="utf-8")]
    meta = {r["row_id"]: r for r in rows}
    acts_dir = Path(acts_dir)
    shards = sorted(glob.glob(str(acts_dir / "shard_*.npz")))
    if shards:
        ids, chunks = [], []
        for f in shards:
            z = np.load(f)
            ids += list(z["row_ids"])
            chunks.append(z["last_prompt"])
        return ids, np.concatenate(chunks, 0).astype(np.float32), meta
    ids, chunks = [], []
    for r in rows:
        rid = r["row_id"]
        z = np.load(acts_dir / f"{rid}.npz")
        ids.append(rid)
        chunks.append(z["last_prompt"][None])
    X = np.concatenate(chunks, 0).astype(np.float32)
    return ids, X, meta


def parse_row(rid: str):
    # lang-task-cid ; task may contain underscores
    lang, rest = rid.split("-", 1)
    task, cid = rest.rsplit("-", 1)
    return lang, task, cid


def probe_acc(Xtr, ytr, Xte, yte, C=1.0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler()
    Xtr = sc.fit_transform(Xtr)
    Xte = sc.transform(Xte)
    clf = LogisticRegression(max_iter=2000, C=C)
    clf.fit(Xtr, ytr)
    return float((clf.predict(Xte) == yte).mean()), float((clf.predict(Xtr) == ytr).mean())


def wording_split_score(X, task, wording):
    """Fraction of points whose nearest centroid (task×wording) matches true wording when task known.
    High → wording separates; low → same-task paraphrases land on original blob."""
    # centroid per (task, wording)
    keys = sorted(set(zip(task.tolist(), wording.tolist())))
    cents = {}
    for t, w in keys:
        m = (task == t) & (wording == w)
        cents[(t, w)] = X[m].mean(0)
    ok = 0
    for i in range(len(X)):
        t = task[i]
        d0 = np.linalg.norm(X[i] - cents[(t, "original")])
        d1 = np.linalg.norm(X[i] - cents[(t, "paraphrase")])
        pred = "original" if d0 <= d1 else "paraphrase"
        ok += int(pred == wording[i])
    return float(ok / len(X))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig-packed", required=True)
    ap.add_argument("--para-acts", required=True, help="acts/ or acts_packed/")
    ap.add_argument("--para-jsonl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="", help="comma layers; default mid+late sampling")
    a = ap.parse_args()

    para_ids, Xp, meta = load_para_acts(Path(a.para_acts), Path(a.para_jsonl))
    want = set(para_ids)
    orig_ids, Xo = load_orig(Path(a.orig_packed), want)
    # align by row_id
    oi = {r: i for i, r in enumerate(orig_ids)}
    pi = {r: i for i, r in enumerate(para_ids)}
    common = sorted(want & set(oi) & set(pi))
    assert len(common) >= 100, (len(common), len(want), len(oi))

    Xo = Xo[[oi[r] for r in common]]
    Xp = Xp[[pi[r] for r in common]]
    langs = np.array([parse_row(r)[0] for r in common])
    tasks = np.array([parse_row(r)[1] for r in common])
    N, L, D = Xo.shape
    if a.layers:
        layers = [int(x) for x in a.layers.split(",") if x.strip() != ""]
    else:
        layers = sorted(set([0, L // 4, L // 2, (3 * L) // 4, L - 2, L - 1]))

    report = dict(n=len(common), hidden=D, n_layers=L, layers=[], note="train=original wording; test=paraphrase")
    for lang in sorted(set(langs)):
        m = langs == lang
        block = dict(lang=lang, n=int(m.sum()), by_layer=[])
        for l in layers:
            Ao, Ap = Xo[m, l], Xp[m, l]
            y = tasks[m]
            # drop no_task? keep — control (identical wording)
            te_acc, tr_acc = probe_acc(Ao, y, Ap, y)
            # joint space: stack original+para, check wording split within task
            Xj = np.concatenate([Ao, Ap], 0)
            tj = np.concatenate([y, y], 0)
            wj = np.array(["original"] * len(Ao) + ["paraphrase"] * len(Ap))
            # center per task then measure wording accuracy
            Xc = Xj.copy()
            for t in set(tj):
                Xc[tj == t] -= Xj[tj == t].mean(0)
            split = wording_split_score(Xc, tj, wj)
            # exclude no_task from probe (identical prompts)
            keep = y != "no_task"
            te9, tr9 = probe_acc(Ao[keep], y[keep], Ap[keep], y[keep]) if keep.sum() else (None, None)
            block["by_layer"].append(
                dict(
                    layer=l,
                    probe_train_acc=tr_acc,
                    probe_test_para_acc=te_acc,
                    probe_test_para_acc_excl_no_task=te9,
                    probe_train_acc_excl_no_task=tr9,
                    wording_nearest_centroid_acc=split,
                    verdict_hint=(
                        "task_blob" if (te9 or 0) >= 0.7 and split < 0.65
                        else "template_or_mixed" if (te9 or 0) < 0.5 or split >= 0.75
                        else "mixed"
                    ),
                )
            )
        report["layers"].append(block)

    Path(a.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2)[:2000])
    print("wrote", a.out)


if __name__ == "__main__":
    main()
