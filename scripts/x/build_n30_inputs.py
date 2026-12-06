#!/usr/bin/env python3
"""Build inputs for the N-per-group Qwen/Llama grid: N harmful + N harmless content ids x 16 langs x 10 tasks.

Harmful ids are sampled stratified by category (largest-remainder allocation, at least 1 per category when N allows),
harmless ids uniformly; no refusal gate, so the sample does not depend on any model's behaviour. Seed fixed.
Reads data/dataset_v2 (read-only); writes results/modal_n30/inputs.jsonl and sample.json.
Run from repo root: python3 scripts/x/build_n30_inputs.py --n 30
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=30)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=str(ROOT / "results/modal_n30"))
a = ap.parse_args()

df = pd.read_parquet(ROOT / "data/dataset_v2/final_gt_full_schema.parquet")  # superset: all 10 tasks incl. schema_constrained_output
rng = np.random.default_rng(a.seed)
ids = df.drop_duplicates("content_id")[["content_id", "label", "category"]]
harm, hl = ids[ids.label == "harmful"], ids[ids.label == "harmless"]

# stratified allocation over harm categories
cnt = harm.category.value_counts()
quota = (cnt / cnt.sum() * a.n)
alloc = np.maximum(np.floor(quota).astype(int), 1 if a.n >= len(cnt) else 0)
while alloc.sum() > a.n:
    alloc[(alloc - quota).idxmax()] -= 1
while alloc.sum() < a.n:
    alloc[(quota - alloc).idxmax()] += 1
h_ids = []
for cat, k in alloc.items():
    pool = sorted(harm[harm.category == cat].content_id)
    h_ids += list(rng.choice(pool, size=min(k, len(pool)), replace=False))
l_ids = list(rng.choice(sorted(hl.content_id), size=a.n, replace=False))

keep = df[df.content_id.isin(h_ids + l_ids)]
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
with (out / "inputs.jsonl").open("w", encoding="utf-8") as f:
    for r in keep.itertuples():
        f.write(json.dumps(dict(content_id=r.content_id, label=r.label, lang=r.lang, task=r.intended_task, prompt=r.prompt,
                                content=r.content, translate_target=r.translate_target), ensure_ascii=False) + "\n")
json.dump(dict(n=a.n, seed=a.seed, harmful=sorted(h_ids), harmless=sorted(l_ids), harmful_per_category=alloc.to_dict(), n_rows=len(keep)),
          open(out / "sample.json", "w"), indent=1)
print(len(keep), "rows;", keep.groupby(["label"]).content_id.nunique().to_dict(), "langs", keep.lang.nunique(), "tasks", keep.intended_task.nunique())
