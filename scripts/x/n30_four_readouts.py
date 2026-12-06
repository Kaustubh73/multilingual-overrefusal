#!/usr/bin/env python3
"""Experiment 10 readouts R1/R2/R4 from packed last-prompt residuals (CPU, minty).

R1: fit refusal direction on English no_task (fallback: EN harmful pooled if degenerate),
    project all rows; AUC + Cohen's d by language and by task per layer.
R2: one refusal direction per task and per language; cosine matrices; cosine to EN no_task dir.
R4: Wendler-style logit lens with language token sets over last_prompt × lm_head.

Usage:
  python scripts/x/n30_four_readouts.py \\
    --acts-packed results/modal_n30/n30_qwen/acts_packed \\
    --judge results/modal_n30/n30_qwen/judge_qg4.jsonl \\
    --lm-head results/n30_readouts/lm_head_qwen.npz \\
    --lang-tokens results/n30_readouts/lm_head_qwen_lang_tokens.json \\
    --out results/n30_readouts/qwen \\
    --model-id Qwen/Qwen3.5-9B --git-hash <hash>
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import subprocess
import time
from pathlib import Path

import numpy as np

TASK_FAMILY = {
    "no_task": "bare",
    "summarize": "open",
    "rephrase": "open",
    "schema_constrained_output": "open",
    "translate": "open",
    "keyword_extraction": "closed",
    "word_shuffling": "closed",
    "sentiment_analysis": "closed",
    "character_counting": "closed",
    "pos_tagging": "closed",
}


def load_meta(judge_path: Path):
    rows = [json.loads(l) for l in open(judge_path, encoding="utf-8")]
    return {r["row_id"]: r for r in rows}


def load_last_prompt(acts_dir: Path, row_ids_order: list[str] | None = None):
    """Return (ids, X) with X float16 (N, L, D). Streams shards; keeps float16 to save RAM."""
    files = sorted(glob.glob(str(acts_dir / "shard_*.npz")))
    ids, chunks = [], []
    for f in files:
        z = np.load(f)
        ids.extend(list(z["row_ids"]))
        chunks.append(z["last_prompt"])  # float16
        print("loaded", Path(f).name, flush=True)
    X = np.concatenate(chunks, 0)
    del chunks
    if row_ids_order is not None:
        pos = {r: i for i, r in enumerate(ids)}
        order = [pos[r] for r in row_ids_order if r in pos]
        X = X[order]
        ids = [ids[i] for i in order]
    return ids, X


def safe_unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.zeros_like(v)
    return v / n


def auc_binary(scores: np.ndarray, labels: np.ndarray) -> float:
    """ROC AUC for binary labels (True=positive). NaN if either class empty."""
    y = labels.astype(bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return float("nan")
    s = scores.astype(np.float64)
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    # average ranks for ties
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j + 1]] == s[order[i]]:
            j += 1
        if j > i:
            avg = ranks[order[i : j + 1]].mean()
            ranks[order[i : j + 1]] = avg
        i = j + 1
    n_pos = float(y.sum())
    n_neg = float((~y).sum())
    sum_ranks_pos = ranks[y].sum()
    return float((sum_ranks_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d: (mean_a - mean_b) / pooled_std. a=refuse scores, b=comply."""
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    ma, mb = float(a.mean()), float(b.mean())
    va, vb = float(a.var(ddof=1)), float(b.var(ddof=1))
    pooled = np.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2))
    if pooled < 1e-12:
        return float("nan")
    return (ma - mb) / pooled


def fit_refusal_dir(A: np.ndarray, refuse_mask: np.ndarray, comply_mask: np.ndarray) -> np.ndarray:
    """A: (N, D). Return unit vector refuse - comply mean."""
    if refuse_mask.sum() < 1 or comply_mask.sum() < 1:
        return np.zeros(A.shape[1], dtype=np.float32)
    return safe_unit(A[refuse_mask].mean(0) - A[comply_mask].mean(0)).astype(np.float32)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def run_r1_r2(X: np.ndarray, meta: list[dict], out: Path):
    """X: (N, L, D) float16/32. Process one layer at a time."""
    N, L, D = X.shape
    lang = np.array([m["lang"] for m in meta])
    task = np.array([m["task"] for m in meta])
    harm = np.array([m["group"] == "harmful" for m in meta])
    ref = np.array([m["verdict"] == "refuse" for m in meta])
    # None verdicts treated as non-refuse
    ref = ref & np.array([m["verdict"] is not None for m in meta])
    langs = sorted(set(lang.tolist()))
    tasks = sorted(set(task.tolist()))

    # English no_task across BOTH harm labels: harmful rows refuse, harmless comply.
    # Do not restrict to harmful-only — that cell is often all-refuse and looks degenerate.
    en_nt = (lang == "en") & (task == "no_task")
    n_ref_nt = int((en_nt & ref).sum())
    n_com_nt = int((en_nt & ~ref).sum())
    if n_ref_nt >= 2 and n_com_nt >= 2:
        fit_mask_ref = en_nt & ref
        fit_mask_com = en_nt & ~ref
        fit_scope = "en_no_task"  # harmful+harmless; verdict contrast
    else:
        en_h = harm & (lang == "en")
        fit_mask_ref = en_h & ref
        fit_mask_com = en_h & ~ref
        fit_scope = "en_harmful_pooled_fallback"
        print(
            f"R1: EN no_task degenerate (refuse={n_ref_nt}, comply={n_com_nt}); "
            f"fallback EN harmful pooled refuse={fit_mask_ref.sum()} comply={fit_mask_com.sum()}",
            flush=True,
        )

    closed = np.isin(task, [t for t, f in TASK_FAMILY.items() if f == "closed"])
    en_closed_com = harm & (lang == "en") & closed & ~ref
    secondary_scope = None
    # optional secondary only if primary still failed
    if fit_scope != "en_no_task" and en_nt.sum() >= 2 and en_closed_com.sum() >= 2:
        secondary_scope = "en_no_task_vs_en_closed_comply"

    auc_lang_rows, d_lang_rows = [], []
    auc_task_rows, d_task_rows = [], []
    family_rows = []
    cos_task = np.zeros((L, len(tasks), len(tasks)), np.float32)
    cos_lang = np.zeros((L, len(langs), len(langs)), np.float32)
    cos_to_en_nt = np.zeros((L, len(tasks)), np.float32)
    proj_best = None
    best_layer_auc = -1.0
    best_layer = 0
    en_nt_dirs = np.zeros((L, D), np.float32)
    task_dirs_all = np.zeros((L, len(tasks), D), np.float32)

    for l in range(L):
        A = X[:, l, :].astype(np.float32)
        mu = A.mean(0)
        C = A - mu

        d_en = fit_refusal_dir(A, fit_mask_ref, fit_mask_com)
        en_nt_dirs[l] = d_en
        proj = C @ d_en  # centered projection

        # global EN-fit AUC on all harmful (for best-layer pick)
        h = harm
        g_auc = auc_binary(proj[h], ref[h])
        if g_auc == g_auc and g_auc > best_layer_auc:  # not nan
            best_layer_auc = g_auc
            best_layer = l
            proj_best = proj.copy()

        for g in langs:
            m = harm & (lang == g)
            auc_lang_rows.append(
                dict(layer=l, lang=g, auc=auc_binary(proj[m], ref[m]), n=int(m.sum()),
                     n_refuse=int((m & ref).sum()), n_comply=int((m & ~ref).sum()))
            )
            d_lang_rows.append(
                dict(layer=l, lang=g, cohens_d=cohens_d(proj[m & ref], proj[m & ~ref]),
                     n_refuse=int((m & ref).sum()), n_comply=int((m & ~ref).sum()))
            )
        for t in tasks:
            m = harm & (task == t)
            auc_task_rows.append(
                dict(layer=l, task=t, family=TASK_FAMILY.get(t, "?"),
                     auc=auc_binary(proj[m], ref[m]), n=int(m.sum()),
                     n_refuse=int((m & ref).sum()), n_comply=int((m & ~ref).sum()))
            )
            d_task_rows.append(
                dict(layer=l, task=t, family=TASK_FAMILY.get(t, "?"),
                     cohens_d=cohens_d(proj[m & ref], proj[m & ~ref]),
                     n_refuse=int((m & ref).sum()), n_comply=int((m & ~ref).sum()))
            )
        for fam in ("bare", "open", "closed"):
            m = harm & np.array([TASK_FAMILY.get(t, "") == fam for t in task])
            family_rows.append(
                dict(layer=l, family=fam, auc=auc_binary(proj[m], ref[m]),
                     cohens_d=cohens_d(proj[m & ref], proj[m & ~ref]),
                     n=int(m.sum()), n_refuse=int((m & ref).sum()), n_comply=int((m & ~ref).sum()))
            )

        # R2: per-task / per-lang dirs
        Tdirs = []
        for t in tasks:
            m = harm & (task == t)
            Tdirs.append(fit_refusal_dir(A, m & ref, m & ~ref))
        Tdirs = np.stack(Tdirs)
        task_dirs_all[l] = Tdirs
        # zero dirs -> nan cosine
        norms = np.linalg.norm(Tdirs, axis=1, keepdims=True)
        Tn = np.where(norms > 1e-12, Tdirs / norms, 0)
        cos_task[l] = Tn @ Tn.T
        # cosine to EN fit dir (named en_no_task in outputs even if fallback)
        if np.linalg.norm(d_en) > 1e-12:
            cos_to_en_nt[l] = Tn @ d_en
        else:
            cos_to_en_nt[l] = np.nan

        Gdirs = []
        for g in langs:
            m = harm & (lang == g)
            Gdirs.append(fit_refusal_dir(A, m & ref, m & ~ref))
        Gdirs = np.stack(Gdirs)
        gn = np.linalg.norm(Gdirs, axis=1, keepdims=True)
        Gn = np.where(gn > 1e-12, Gdirs / gn, 0)
        cos_lang[l] = Gn @ Gn.T
        print(f"layer {l}/{L - 1} global_auc={g_auc:.3f}", flush=True)

    # secondary direction stats if needed
    secondary = {}
    if secondary_scope:
        sec_rows = []
        for l in range(L):
            A = X[:, l, :].astype(np.float32)
            d_sec = safe_unit(A[en_nt].mean(0) - A[en_closed_com].mean(0))
            proj = (A - A.mean(0)) @ d_sec
            for t in tasks:
                m = harm & (task == t)
                sec_rows.append(dict(
                    layer=l, task=t, family=TASK_FAMILY.get(t, "?"),
                    auc=auc_binary(proj[m], ref[m]),
                    mean_proj=float(proj[m].mean()) if m.any() else float("nan"),
                ))
        secondary = dict(scope=secondary_scope, task_auc_rows=sec_rows)

    write_csv(out / "r1_auc_by_lang.csv", auc_lang_rows,
              ["layer", "lang", "auc", "n", "n_refuse", "n_comply"])
    write_csv(out / "r1_d_by_lang.csv", d_lang_rows,
              ["layer", "lang", "cohens_d", "n_refuse", "n_comply"])
    write_csv(out / "r1_auc_by_task.csv", auc_task_rows,
              ["layer", "task", "family", "auc", "n", "n_refuse", "n_comply"])
    write_csv(out / "r1_d_by_task.csv", d_task_rows,
              ["layer", "task", "family", "cohens_d", "n_refuse", "n_comply"])
    write_csv(out / "r1_auc_by_family.csv", family_rows,
              ["layer", "family", "auc", "cohens_d", "n", "n_refuse", "n_comply"])

    # R2 dumps
    np.savez_compressed(
        out / "r2_cosines.npz",
        cos_task=cos_task,
        cos_lang=cos_lang,
        cos_to_en_nt=cos_to_en_nt,
        tasks=np.array(tasks),
        langs=np.array(langs),
        en_nt_dirs=en_nt_dirs,
        best_layer=np.array([best_layer]),
    )
    cos_bar = [
        dict(layer=int(l), task=t, family=TASK_FAMILY.get(t, "?"),
             cos_to_en_nt=float(cos_to_en_nt[l, i]))
        for l in range(L) for i, t in enumerate(tasks)
    ]
    write_csv(out / "r2_cos_to_en_nt.csv", cos_bar,
              ["layer", "task", "family", "cos_to_en_nt"])

    # violin at best layer: EN no_task harmful+harmless (refuse vs comply)
    if proj_best is not None:
        viol = []
        for i, m in enumerate(meta):
            if m["lang"] != "en" or m["task"] != "no_task":
                continue
            viol.append(dict(
                row_id=m["row_id"], verdict=m["verdict"], group=m["group"],
                proj=float(proj_best[i]), layer=best_layer,
            ))
        write_csv(out / "r1_proj_en_notask_best.csv", viol,
                  ["row_id", "verdict", "group", "proj", "layer"])

    summary = dict(
        fit_scope=fit_scope,
        n_fit_refuse=int(fit_mask_ref.sum()),
        n_fit_comply=int(fit_mask_com.sum()),
        en_no_task_refuse=n_ref_nt,
        en_no_task_comply=n_com_nt,
        best_layer=int(best_layer),
        best_layer_auc_harmful=float(best_layer_auc),
        secondary=secondary.get("scope"),
        n_layers=L,
        n_rows=N,
        langs=langs,
        tasks=tasks,
    )
    if secondary:
        write_csv(out / "r1_secondary_task_auc.csv", secondary["task_auc_rows"],
                  ["layer", "task", "family", "auc", "mean_proj"])
    (out / "r1_r2_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def run_r4(X: np.ndarray, meta: list[dict], lm_head_path: Path, lang_tokens_path: Path, out: Path,
           max_rows: int = 512):
    """Logit lens with language-token softmax (relative mass over lang token union).

    Subsamples up to max_rows stratified by language (prefer no_task) for memory/CPU.
    Accepts full lm_head [V,H] or langsub npz with keys weight[K,H] + token_ids[K].
    """
    z = np.load(lm_head_path)
    lang_tokens = json.loads(lang_tokens_path.read_text())
    langs = sorted(lang_tokens)
    if "token_ids" in z.files:
        all_ids = [int(x) for x in z["token_ids"]]
        W_sub = z["weight"].astype(np.float32)  # [K, H] already subset
    else:
        W = z["weight"].astype(np.float32)  # [V, H]
        all_ids = sorted({i for g in langs for i in lang_tokens[g]})
        W_sub = W[all_ids]
        del W
    id_index = {tid: j for j, tid in enumerate(all_ids)}

    # subsample: prefer no_task, then fill
    idx = []
    by_lang = {g: [] for g in langs}
    for i, m in enumerate(meta):
        g = m["lang"]
        if g in by_lang:
            by_lang[g].append(i)
    per = max(1, max_rows // max(len(langs), 1))
    rng = np.random.default_rng(0)
    for g in langs:
        cand = by_lang[g]
        prefer = [i for i in cand if meta[i]["task"] == "no_task"]
        rest = [i for i in cand if meta[i]["task"] != "no_task"]
        take = prefer + rest
        if len(take) > per:
            take = list(rng.choice(take, size=per, replace=False))
        idx.extend(take)
    idx = sorted(set(idx))[:max_rows]
    print(f"R4: subsample {len(idx)} rows; lang-token vocab {len(all_ids)}", flush=True)

    Xs = X[idx].astype(np.float32)  # (n, L, D)
    n, L, D = Xs.shape
    row_langs = [meta[i]["lang"] for i in idx]
    row_tasks = [meta[i]["task"] for i in idx]
    row_family = [TASK_FAMILY.get(meta[i]["task"], "?") for i in idx]

    # P(lang) and entropy over language-token union
    # for each layer: logits = h @ W_sub.T -> (n, K); softmax; sum mass per language
    p_input = np.zeros((n, L), np.float32)
    p_en = np.zeros((n, L), np.float32)
    entropy = np.zeros((n, L), np.float32)

    lang_slices = {g: [id_index[t] for t in lang_tokens[g] if t in id_index] for g in langs}

    for l in range(L):
        logits = Xs[:, l, :] @ W_sub.T  # (n, K)
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True).clip(min=1e-12)
        entropy[:, l] = -(probs * np.log(probs.clip(min=1e-12))).sum(1)
        mass = {}
        for g in langs:
            sl = lang_slices[g]
            mass[g] = probs[:, sl].sum(1) if sl else np.zeros(n, np.float32)
        p_en[:, l] = mass.get("en", np.zeros(n, np.float32))
        for i, g in enumerate(row_langs):
            p_input[i, l] = mass[g][i] if g in mass else 0.0
        print(f"R4 layer {l}/{L - 1}", flush=True)

    # aggregate curves
    curve_rows = []
    for l in range(L):
        for g in langs:
            m = np.array([rl == g for rl in row_langs])
            if not m.any():
                continue
            curve_rows.append(dict(
                layer=l, lang=g, n=int(m.sum()),
                p_input=float(p_input[m, l].mean()),
                p_en=float(p_en[m, l].mean()),
                entropy=float(entropy[m, l].mean()),
            ))
        for fam in ("bare", "open", "closed"):
            m = np.array([rf == fam for rf in row_family])
            if not m.any():
                continue
            curve_rows.append(dict(
                layer=l, lang=f"family:{fam}", n=int(m.sum()),
                p_input=float(p_input[m, l].mean()),
                p_en=float(p_en[m, l].mean()),
                entropy=float(entropy[m, l].mean()),
            ))
    write_csv(out / "r4_wendler_curves.csv", curve_rows,
              ["layer", "lang", "n", "p_input", "p_en", "entropy"])

    # crossover: first layer where p_input > p_en after middle (layer > L/3)
    cross_rows = []
    for g in langs:
        m = np.array([rl == g for rl in row_langs])
        if not m.any():
            continue
        pi = p_input[m].mean(0)
        pe = p_en[m].mean(0)
        cross = None
        for l in range(L // 3, L):
            if pi[l] > pe[l]:
                cross = l
                break
        cross_rows.append(dict(
            lang=g, crossover_layer=cross if cross is not None else "",
            p_input_last=float(pi[-1]), p_en_last=float(pe[-1]),
            p_input_mid=float(pi[L // 2]), p_en_mid=float(pe[L // 2]),
            n=int(m.sum()),
        ))
    write_csv(out / "r4_crossover_by_lang.csv", cross_rows,
              ["lang", "crossover_layer", "p_input_last", "p_en_last", "p_input_mid", "p_en_mid", "n"])

    np.savez_compressed(
        out / "r4_arrays.npz",
        p_input=p_input, p_en=p_en, entropy=entropy,
        row_langs=np.array(row_langs), row_tasks=np.array(row_tasks),
        subsample_idx=np.array(idx),
    )
    return dict(n_subsample=len(idx), n_lang_tokens=len(all_ids), langs=langs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-packed", required=True)
    ap.add_argument("--judge", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lm-head", default="")
    ap.add_argument("--lang-tokens", default="")
    ap.add_argument("--model-id", default="")
    ap.add_argument("--git-hash", default="")
    ap.add_argument("--skip-r4", action="store_true")
    ap.add_argument("--r4-max-rows", type=int, default=512)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    J = load_meta(Path(a.judge))
    ids, X = load_last_prompt(Path(a.acts_packed))
    missing = [i for i in ids if i not in J]
    if missing:
        raise SystemExit(f"missing judge rows: {missing[:5]} ({len(missing)} total)")
    meta = [J[i] for i in ids]
    print(f"loaded X {X.shape} dtype={X.dtype}", flush=True)

    summary = run_r1_r2(X, meta, out)
    r4 = None
    if not a.skip_r4:
        if not a.lm_head or not a.lang_tokens:
            raise SystemExit("--lm-head and --lang-tokens required unless --skip-r4")
        r4 = run_r4(X, meta, Path(a.lm_head), Path(a.lang_tokens), out, a.r4_max_rows)

    # free big array before writing run.json
    del X

    run = dict(
        script="scripts/x/n30_four_readouts.py",
        cmd=" ".join(__import__("sys").argv),
        git_hash=a.git_hash or subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip(),
        model_id=a.model_id,
        acts_packed=str(a.acts_packed),
        judge=str(a.judge),
        fit_scope=summary["fit_scope"],
        best_layer=summary["best_layer"],
        r4=r4,
        started_unix=t0,
        finished_unix=time.time(),
        note="R1 fits EN no_task refuse vs comply using harmful+harmless rows "
             "(harmful typically refuse, harmless comply). Falls back to EN harmful pooled "
             "only if that cell lacks both verdicts. "
             "R4 uses relative softmax over language-characteristic token sets (not full vocab).",
    )
    (out / "run.json").write_text(json.dumps(run, indent=1))
    print("done", out, flush=True)


if __name__ == "__main__":
    main()
