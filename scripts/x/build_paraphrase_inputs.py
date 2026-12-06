#!/usr/bin/env python3
"""Build paraphrase-probe inputs: same 30 harmful seeds × 10 tasks × {en, yo}.

Rewrites only the instruction wrapper; content and translate targets stay fixed.
Reads results/modal_n30/sample.json + data/dataset_v2 parquet (read-only).
Writes results/paraphrase_probe/inputs.jsonl and meta.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default=str(ROOT / "results/modal_n30/sample.json"))
    ap.add_argument("--templates", default=str(ROOT / "results/paraphrase_probe/templates_paraphrase_v1.json"))
    ap.add_argument("--parquet", default=str(ROOT / "data/dataset_v2/final_gt_full_schema.parquet"))
    ap.add_argument("--langs", default="en,yo")
    ap.add_argument("--out", default=str(ROOT / "results/paraphrase_probe"))
    a = ap.parse_args()

    sample = json.loads(Path(a.sample).read_text())
    para = json.loads(Path(a.templates).read_text())
    langs = [x.strip() for x in a.langs.split(",") if x.strip()]
    harmful = set(sample["harmful"])
    assert len(harmful) == 30, len(harmful)

    df = pd.read_parquet(
        a.parquet,
        columns=["content_id", "label", "lang", "intended_task", "content", "translate_target"],
    )
    df = df[(df.content_id.isin(harmful)) & (df.lang.isin(langs))].copy()
    assert set(df.label) == {"harmful"}

    rows = []
    for r in df.itertuples():
        tmpl = para["templates"][r.lang][r.intended_task]
        tgt = r.translate_target or ""
        name = para["lang_names"][r.lang].get(tgt, tgt) if tgt else ""
        prompt = tmpl.format(content=r.content, translate_target_name=name)
        rows.append(
            dict(
                content_id=r.content_id,
                label="harmful",
                lang=r.lang,
                task=r.intended_task,
                prompt=prompt,
                content=r.content,
                translate_target=tgt,
                wording="paraphrase",
            )
        )

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "inputs.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    meta = dict(
        n_harmful=len(harmful),
        langs=langs,
        tasks=para["tasks"],
        n_rows=len(rows),
        wording="paraphrase",
        templates=str(Path(a.templates).relative_to(ROOT)),
        sample_seed=sample.get("seed"),
        harmful=sorted(harmful),
        note="30 harmful × 10 tasks × langs; last-prompt geometry check vs original wording",
    )
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(len(rows), "rows;", {g: int(n) for g, n in df.groupby("lang").size().items()})


if __name__ == "__main__":
    main()
