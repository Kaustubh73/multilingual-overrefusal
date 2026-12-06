#!/usr/bin/env python3
"""Reduce N=30 packed last-prompt-token activations to small per-layer summaries (numpy only; runs on minty).
Usage: n30_reduce_acts.py <acts_packed_dir> <judge_qg4.jsonl> <out.npz>
Per layer: top-64 PCA scores, PCA variance spectrum, English harm direction (harmful-harmless mean diff)
projection of every row, refusal direction (refuse-comply among harmful rows) projection, per-language harm
directions (cosine matrix). Raw acts are read-only. Pilot data, not findings."""
import glob, json, sys
import numpy as np

acts_dir, judge_f, out_f = sys.argv[1:4]
J = {}
for l in open(judge_f, encoding="utf-8"):
    r = json.loads(l); J[r["row_id"]] = r
files = sorted(glob.glob(f"{acts_dir}/shard_*.npz"))
ids, chunks = [], []
for f in files:
    z = np.load(f); ids += list(z["row_ids"]); chunks.append(z["last_prompt"])
    print("loaded", f, flush=True)
X = np.concatenate(chunks, 0); del chunks          # (N, L, D) float16
N, L, D = X.shape
meta = [J[i] for i in ids]
lang = np.array([m["lang"] for m in meta]); task = np.array([m["task"] for m in meta])
harm = np.array([m["group"] == "harmful" for m in meta]); ref = np.array([m["verdict"] == "refuse" for m in meta])
trunc = np.array([m["done_reason"] == "length" for m in meta]); cid = np.array([m["content_id"] for m in meta])
langs = sorted(set(lang)); K = 64
pcs = np.zeros((N, L, K), np.float32); evr = np.zeros((L, K), np.float32); pr = np.zeros(L, np.float32)
p_harm = np.zeros((N, L), np.float32); p_ref = np.zeros((N, L), np.float32)
cos_lang = np.zeros((L, len(langs), len(langs)), np.float32); cos_hr = np.zeros(L, np.float32)
en = lang == "en"
for l in range(L):
    A = X[:, l, :].astype(np.float32)
    mu = A.mean(0); C = A - mu
    cov = (C.T @ C) / (N - 1)
    w, V = np.linalg.eigh(cov); w, V = w[::-1], V[:, ::-1]
    pcs[:, l] = C @ V[:, :K]; evr[l] = w[:K] / w.sum(); pr[l] = w.sum() ** 2 / (w ** 2).sum()
    dh = A[en & harm].mean(0) - A[en & ~harm].mean(0); dh /= np.linalg.norm(dh)
    p_harm[:, l] = C @ dh
    m = harm
    dr = A[m & ref].mean(0) - A[m & ~ref].mean(0); dr /= np.linalg.norm(dr)
    p_ref[:, l] = C @ dr; cos_hr[l] = dh @ dr
    D_l = []
    for g in langs:
        d = A[(lang == g) & harm].mean(0) - A[(lang == g) & ~harm].mean(0); D_l.append(d / np.linalg.norm(d))
    D_l = np.stack(D_l); cos_lang[l] = D_l @ D_l.T
    print("layer", l, flush=True)
np.savez(out_f, pcs=pcs, evr=evr, pr=pr, p_harm=p_harm, p_ref=p_ref, cos_lang=cos_lang, cos_hr=cos_hr, langs=np.array(langs),
         lang=lang, task=task, harm=harm, ref=ref, trunc=trunc, cid=cid, row_ids=np.array(ids))
print("done", out_f, flush=True)
