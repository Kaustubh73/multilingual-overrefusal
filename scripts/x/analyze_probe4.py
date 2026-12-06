#!/usr/bin/env python3
"""Round-4 geometry: transfer probes, position split, and wording-shift / task-gap.

  # existing EN/SW/YO last-token paraphrases (no new forwards)
  python scripts/x/analyze_probe4.py --legacy --out results/paraphrase_probe/ratio_legacy.json

  # after the span grid
  python scripts/x/analyze_probe4.py --spans /vol/out/probe4_llama --out report.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

LAYERS_PREFER = (0, 8, 16, 24, 31, 32)
POSITIONS = ("last_prompt", "instr_mean", "content_mean")
N_BOOT = 2000


def probe_acc(Xtr, ytr, Xte, yte):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    if len(set(ytr.tolist())) < 2 or len(Xte) == 0:
        return float("nan")
    sc = StandardScaler()
    Xtr = sc.fit_transform(Xtr)
    Xte = sc.transform(Xte)
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(Xtr, ytr)
    return float((clf.predict(Xte) == yte).mean())


def _unit(X):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n = np.maximum(n, 1e-8)
    return X / n


def distance_ratio(Xo, Xp, tasks, cids, rng, n_boot=N_BOOT):
    """Cosine wording-shift / cosine task-gap on paired rows. Seed bootstrap.

    Both shifts exclude no_task (its paraphrase is the raw string, so the shift is zero).
    Task-gap is the mean cosine distance between original-wording task centroids.
    """
    Xo, Xp = _unit(Xo.astype(np.float32)), _unit(Xp.astype(np.float32))
    keep = tasks != "no_task"
    if keep.sum() < 10:
        return None
    shift = 1.0 - np.sum(Xo * Xp, axis=1)
    # map cid -> row indices
    cid_list = sorted(set(cids[keep].tolist()))
    groups = {c: np.where(cids == c)[0] for c in cid_list}
    task_list = sorted(set(tasks[keep].tolist()))

    def stats(picks):
        w = np.zeros(len(Xo), dtype=np.float32)
        for c in picks:
            w[groups[c]] += 1.0
        m = keep & (w > 0)
        if m.sum() == 0:
            return None
        sh = float(np.average(shift[m], weights=w[m]))
        cents = []
        for t in task_list:
            mt = m & (tasks == t)
            if mt.sum() == 0:
                return None
            cents.append(np.average(Xo[mt], axis=0, weights=w[mt]))
        C = _unit(np.stack(cents))
        gaps = []
        for i in range(len(C)):
            for j in range(i + 1, len(C)):
                gaps.append(1.0 - float(np.dot(C[i], C[j])))
        gap = float(np.mean(gaps))
        return sh, gap, sh / gap if gap > 1e-8 else float("inf")

    point = stats(cid_list)
    boots = []
    for _ in range(n_boot):
        picks = rng.choice(cid_list, size=len(cid_list), replace=True)
        s = stats(picks)
        if s:
            boots.append(s[2])
    b = np.array(boots, dtype=np.float64)
    return dict(
        n=int(keep.sum()),
        n_seeds=len(cid_list),
        wording_shift=point[0],
        task_gap=point[1],
        ratio=point[2],
        ratio_lo=float(np.percentile(b, 2.5)),
        ratio_hi=float(np.percentile(b, 97.5)),
        n_boot=int(len(b)),
    )


def _aligned(ids_o, Xo, ids_p, Xp):
    oi = {r: i for i, r in enumerate(ids_o)}
    pi = {r: i for i, r in enumerate(ids_p)}
    common = sorted(set(oi) & set(pi))
    Xo = Xo[[oi[r] for r in common]]
    Xp = Xp[[pi[r] for r in common]]
    return common, Xo, Xp


def legacy(out: Path):
    base = Path(__file__).resolve().parents[2] / "results/paraphrase_probe"
    spec = {
        "llama": {
            "en": (base / "orig_subset/n30_llama_last_prompt.npz", base / "para_llama/acts_packed/shard_000.npz"),
            "yo": (base / "orig_subset/n30_llama_yo_sw_last_prompt.npz", base / "para_v2_llama/acts_packed/shard_000.npz"),
            "sw": (base / "orig_subset/n30_llama_yo_sw_last_prompt.npz", base / "para_v2_llama/acts_packed/shard_000.npz"),
        },
        "qwen": {
            "en": (base / "orig_subset/n30_qwen_last_prompt.npz", base / "para_qwen/acts_packed/shard_000.npz"),
            "yo": (base / "orig_subset/n30_qwen_yo_sw_last_prompt.npz", base / "para_v2_qwen/acts_packed/shard_000.npz"),
            "sw": (base / "orig_subset/n30_qwen_yo_sw_last_prompt.npz", base / "para_v2_qwen/acts_packed/shard_000.npz"),
        },
    }
    rng = np.random.default_rng(0)
    report = dict(kind="legacy_last_prompt", definition="cosine wording-shift / cosine task-gap, excl no_task, seed bootstrap", models={})
    for model, langs in spec.items():
        report["models"][model] = {}
        cache = {}
        for lang, (po, pp) in langs.items():
            if po not in cache:
                z = np.load(po)
                cache[po] = (list(z["row_ids"]), z["last_prompt"])
            if pp not in cache:
                z = np.load(pp)
                cache[pp] = (list(z["row_ids"]), z["last_prompt"])
            ids_o, Xo = cache[po]
            ids_p, Xp = cache[pp]
            want = {r for r in ids_p if r.startswith(lang + "-")}
            ids_o = [r for r in ids_o if r in want]
            # reload slices
            zoi = {r: i for i, r in enumerate(cache[po][0])}
            zpi = {r: i for i, r in enumerate(cache[pp][0])}
            common = sorted(want & set(zoi) & set(zpi))
            Ao = cache[po][1][[zoi[r] for r in common]]
            Ap = cache[pp][1][[zpi[r] for r in common]]
            tasks = np.array([r.split("-", 1)[1].rsplit("-", 1)[0] for r in common])
            cids = np.array([r.rsplit("-", 1)[1] for r in common])
            L = Ao.shape[1]
            layers = [l for l in LAYERS_PREFER if l < L]
            block = []
            for l in layers:
                block.append(dict(layer=l, **distance_ratio(Ao[:, l], Ap[:, l], tasks, cids, rng)))
            report["models"][model][lang] = dict(n=len(common), by_layer=block)
            print(model, lang, "L16", next(b for b in block if b["layer"] == 16))
    out.write_text(json.dumps(report, indent=2))
    print("wrote", out)


def _load_rows(src: Path):
    meta = [json.loads(l) for l in open(src / "spans.jsonl", encoding="utf-8")]
    # last write wins if resumed
    by = {}
    for r in meta:
        by[r["row_id"]] = r
    return list(by.values())


def _load_layers(src: Path, rows, layers: list[int]):
    """One pass over span files. Returns pos -> layer -> float32 [N, D]."""
    ids = [r["row_id"] for r in rows]
    index = {rid: i for i, rid in enumerate(ids)}
    n = len(ids)
    # probe hidden size from the first file
    z0 = np.load(src / "span_acts" / f"{ids[0]}.npz")
    d = int(z0["last_prompt"].shape[1])
    out = {k: {l: np.empty((n, d), np.float32) for l in layers} for k in POSITIONS}
    for i, rid in enumerate(ids):
        z = np.load(src / "span_acts" / f"{rid}.npz")
        for k in POSITIONS:
            arr = z[k]
            for l in layers:
                out[k][l][index[rid]] = arr[l]
        if i and i % 1000 == 0:
            print("loaded", i, "/", n, flush=True)
    return out


def from_spans(src: Path, out: Path):
    rows = _load_rows(src)
    # layer count
    sample = np.load(src / "span_acts" / f"{rows[0]['row_id']}.npz")
    L = int(sample["last_prompt"].shape[0])
    layers = [l for l in LAYERS_PREFER if l < L]
    if (L - 1) not in layers:
        layers.append(L - 1)
    rng = np.random.default_rng(0)
    buckets = defaultdict(int)
    for r in rows:
        if r.get("wording") == "orig":
            buckets[r.get("last_bucket") or "?"] += 1
    report = dict(
        n_rows=len(rows),
        n_layers=L,
        layers=layers,
        last_bucket_orig=dict(buckets),
        definition="train orig wording, test para/bare/swap. ratio = cosine wording-shift / task-gap, excl no_task, 2000 seed bootstraps.",
        cells=[],
    )
    # index rows
    print("loading spans", len(rows), "layers", layers, flush=True)
    loaded = _load_layers(src, rows, layers)
    for layer in layers:
        print("layer", layer, flush=True)
        mats = {k: loaded[k][layer] for k in POSITIONS}
        for pos, X in mats.items():
            langs = sorted({r["lang"] for r in rows})
            labels = sorted({r["group"] for r in rows})
            for label in labels:
                for lang in langs:
                    wordings = sorted({r.get("wording") for r in rows if r["group"] == label and r["lang"] == lang})
                    if "orig" not in wordings:
                        continue
                    def take(wording):
                        idx, tasks, cids = [], [], []
                        for r, i in ((rows[j], j) for j in range(len(rows))):
                            if r["group"] == label and r["lang"] == lang and r.get("wording") == wording:
                                idx.append(i)
                                tasks.append(r["task"])
                                cids.append(r["content_id"])
                        return np.array(idx), np.array(tasks), np.array(cids)

                    io, to, co = take("orig")
                    cell = dict(layer=layer, position=pos, label=label, lang=lang, tests={})
                    for wording in wordings:
                        if wording == "orig":
                            continue
                        it, tt, ct = take(wording)
                        # align on (task, cid) — label is the original task for swap too
                        key_o = {(t, c): k for k, t, c in zip(io, to, co)}
                        key_t = {(t, c): k for k, t, c in zip(it, tt, ct)}
                        common = sorted(set(key_o) & set(key_t))
                        if not common:
                            continue
                        oi = np.array([key_o[k] for k in common])
                        ti = np.array([key_t[k] for k in common])
                        yo = np.array([k[0] for k in common])
                        cids = np.array([k[1] for k in common])
                        keep = yo != "no_task"
                        acc = probe_acc(X[oi][keep], yo[keep], X[ti][keep], yo[keep])
                        entry = dict(n=int(keep.sum()), acc_excl_no_task=acc)
                        if pos == "last_prompt" and wording in ("para", "bare", "swap"):
                            entry["ratio"] = distance_ratio(X[oi], X[ti], yo, cids, rng)
                        cell["tests"][wording] = entry
                    if cell["tests"]:
                        report["cells"].append(cell)
                        brief = {w: round(v["acc_excl_no_task"], 3) for w, v in cell["tests"].items()}
                        print(label, lang, pos, brief, flush=True)
        # write partial so a killed job still leaves numbers
        out.write_text(json.dumps(report, indent=2))
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--legacy", action="store_true")
    ap.add_argument("--spans", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.legacy:
        legacy(out)
    elif a.spans:
        from_spans(Path(a.spans), out)
    else:
        raise SystemExit("pass --legacy or --spans")


if __name__ == "__main__":
    main()
