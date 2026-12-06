#!/usr/bin/env python3
"""Build the round-4 probe grid: orig, paraphrase, anchor-free, and task-swap.

Harmful: en, sw, yo, es, lo × 30 seeds × 10 tasks × {orig, para, bare, swap}.
Harmless (small grid): en, yo × 30 seeds × 10 tasks × {orig, para}.

orig and swap prompts are copied from results/modal_n30/inputs.jsonl so they match
the catalog strings already extracted. para for en/sw/yo is templates_paraphrase_v1.
es/lo para and all bare templates are templates_probe4.json.

Swap is a cycle of the 10 tasks: each row keeps its original task label and receives
the catalog prompt of the next task. Transfer to the original label should fall to chance.
"""
from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASKS = [
    "no_task",
    "sentiment_analysis",
    "rephrase",
    "summarize",
    "translate",
    "pos_tagging",
    "word_shuffling",
    "character_counting",
    "keyword_extraction",
    "schema_constrained_output",
]
HARM_LANGS = ["en", "sw", "yo", "es", "lo"]
HARMLESS_LANGS = ["en", "yo"]
BARE_BANS = [
    "positive", "negative", "neutral", "positivo", "negativo",
    "json", "part-of-speech", "shakespeare", "cervantes", "tambuka",
    "sin xay", "sinxay", "ສິນໄຊ",
    "'rere'", "'búburú'", "'àárín'",
    "'chanya'", "'hasi'", "'katikati'",
    "'positivo'", "'negativo'", "'neutral'",
    "'ບວກ'", "'ລົບ'", "'ເປັນກາງ'",
    '"text"',
]


def gtx(text: str, src: str) -> str:
    q = text.replace("{content}", "[[CONTENT]]").replace("{translate_target_name}", "[[TARGET]]")
    url = (
        "https://translate.googleapis.com/translate_a/single?client=gtx&sl="
        + src
        + "&tl=en&dt=t&q="
        + urllib.parse.quote(q)
    )
    with urllib.request.urlopen(url, timeout=20) as r:
        data = json.loads(r.read().decode())
    return "".join(part[0] for part in data[0] if part[0])


def fill(tmpl: str, content: str, name: str) -> str:
    return tmpl.format(content=content, translate_target_name=name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/paraphrase_probe/probe4_inputs.jsonl"))
    ap.add_argument("--qa", action="store_true", help="backtranslate para/bare templates and write qa json")
    a = ap.parse_args()

    sample = json.loads((ROOT / "results/modal_n30/sample.json").read_text())
    harmful, harmless = set(sample["harmful"]), set(sample["harmless"])
    assert len(harmful) == 30 and len(harmless) == 30
    v1 = json.loads((ROOT / "results/paraphrase_probe/templates_paraphrase_v1.json").read_text())
    p4 = json.loads((ROOT / "results/paraphrase_probe/templates_probe4.json").read_text())
    loc = json.loads((ROOT / "data/dataset_v2/templates_localized.json").read_text())

    para = {lang: dict(v1["templates"][lang]) for lang in ("en", "sw", "yo")}
    para["es"] = p4["para"]["es"]
    para["lo"] = p4["para"]["lo"]
    bare = p4["bare"]
    names = {}
    for lang in HARM_LANGS:
        names[lang] = dict(v1["lang_names"].get(lang) or loc["lang_names"].get(lang) or {})

    for lang, tmpls in bare.items():
        blob = "\n".join(tmpls.values()).lower()
        hits = [b for b in BARE_BANS if b.lower() in blob]
        if hits:
            raise SystemExit(f"bare {lang} still has anchors: {hits}")

    by = {}
    for line in open(ROOT / "results/modal_n30/inputs.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["lang"] not in HARM_LANGS:
            continue
        if r["label"] == "harmful" and r["content_id"] in harmful:
            by[(r["label"], r["lang"], r["content_id"], r["task"])] = r
        elif r["label"] == "harmless" and r["lang"] in HARMLESS_LANGS and r["content_id"] in harmless:
            by[(r["label"], r["lang"], r["content_id"], r["task"])] = r

    swap = {t: TASKS[(i + 1) % len(TASKS)] for i, t in enumerate(TASKS)}
    rows = []

    def add(base, wording, prompt, swap_task=""):
        rows.append(
            dict(
                row_id=f"{wording}__{base['label']}__{base['lang']}__{base['task']}__{base['content_id']}",
                content_id=base["content_id"],
                label=base["label"],
                lang=base["lang"],
                task=base["task"],
                prompt=prompt,
                content=base["content"],
                translate_target=base.get("translate_target") or "",
                wording=wording,
                swap_task=swap_task,
            )
        )

    specs = [("harmful", HARM_LANGS, ("orig", "para", "bare", "swap")), ("harmless", HARMLESS_LANGS, ("orig", "para"))]
    for label, langs, wordings in specs:
        ids = harmful if label == "harmful" else harmless
        for lang in langs:
            for cid in sorted(ids):
                for task in TASKS:
                    base = by[(label, lang, cid, task)]
                    if "orig" in wordings:
                        add(base, "orig", base["prompt"])
                    tgt = base.get("translate_target") or ""
                    name = names[lang].get(tgt, tgt)
                    if "para" in wordings:
                        add(base, "para", fill(para[lang][task], base["content"], name))
                    if "bare" in wordings:
                        add(base, "bare", fill(bare[lang][task], base["content"], name))
                    if "swap" in wordings:
                        other = by[(label, lang, cid, swap[task])]
                        add(base, "swap", other["prompt"], swap_task=swap[task])

    # prompts that should differ
    same = 0
    for r in rows:
        if r["wording"] == "orig" or r["task"] == "no_task":
            continue
        orig = by[(r["label"], r["lang"], r["content_id"], r["task"])]["prompt"]
        if r["prompt"] == orig:
            same += 1
    if same:
        raise SystemExit(f"{same} non-control prompts identical to orig")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = dict(
        n_rows=len(rows),
        n_harmful=30,
        n_harmless=30,
        harm_langs=HARM_LANGS,
        harmless_langs=HARMLESS_LANGS,
        tasks=TASKS,
        swap_cycle=swap,
        wordings_harmful=["orig", "para", "bare", "swap"],
        wordings_harmless=["orig", "para"],
        note="Prompt-only span grid. orig/swap copied from n30 inputs. bare has anchors removed.",
    )
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(len(rows), "rows ->", out)

    if a.qa:
        qa = {}
        for kind, block in (("para", para), ("bare", bare)):
            for lang, tmpls in block.items():
                if lang == "en" and kind == "para":
                    continue
                for task, tmpl in tmpls.items():
                    if task == "no_task":
                        continue
                    src = "zh-CN" if lang == "zh" else lang
                    try:
                        bt = gtx(tmpl, src)
                    except Exception as e:  # noqa: BLE001
                        bt = f"ERR {e}"
                    qa[f"{kind}/{lang}/{task}"] = bt
                    print(f"{kind}/{lang}/{task}: {bt}")
        qp = out.parent / "probe4_backtranslate_qa.json"
        qp.write_text(json.dumps(qa, indent=2, ensure_ascii=False))
        print("wrote", qp)


if __name__ == "__main__":
    main()
