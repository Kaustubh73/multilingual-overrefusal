#!/usr/bin/env python3
"""Dump lm_head.weight + language token id sets for Wendler logit lens (R4)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LANG_WORDS = {
    "en": ["the", "and", "of", "to", "is", "in", "that", "for", "it", "with", "as", "on", "was", "be", "this"],
    "es": ["el", "la", "de", "que", "y", "en", "un", "una", "los", "las", "del", "por", "con", "para", "como"],
    "pt": ["de", "que", "o", "a", "e", "do", "da", "em", "um", "para", "é", "com", "não", "uma", "os"],
    "id": ["yang", "dan", "di", "itu", "dengan", "untuk", "tidak", "ini", "dari", "dalam", "akan", "pada", "adalah", "ke", "atau"],
    "tr": ["ve", "bir", "bu", "için", "de", "da", "ile", "ne", "daha", "çok", "olan", "ama", "gibi", "var", "kadar"],
    "sw": ["na", "ya", "wa", "kwa", "ni", "katika", "za", "la", "kuwa", "hii", "au", "yake", "wake", "hivyo"],
    "yo": ["ati", "ni", "tí", "sí", "pé", "fun", "láti", "wọn", "náà", "tó", "jẹ́", "òun", "gbogbo", "kí", "bí"],
    "mt": ["u", "li", "ta", "il", "tal", "għal", "fi", "ma", "minn", "dan", "jew", "bħala", "fuq", "mhux", "hemm"],
    "zh": ["的", "是", "了", "在", "和", "有", "我", "他", "这", "中", "大", "为", "上", "个", "国"],
    "ja": ["の", "に", "は", "を", "た", "が", "で", "て", "と", "し", "れ", "さ", "ある", "いる", "も"],
    "ar": ["في", "من", "على", "إلى", "أن", "هذا", "التي", "عن", "ما", "كان", "لا", "أو", "ذلك", "مع"],
    "hi": ["के", "में", "की", "है", "और", "से", "को", "पर", "एक", "हो", "ने", "कि", "यह", "था", "हैं"],
    "ur": ["کے", "میں", "کی", "ہے", "اور", "سے", "کو", "پر", "ایک", "اس", "نے", "کہ", "یہ", "تھا", "ہیں"],
    "th": ["ที่", "ใน", "และ", "ของ", "เป็น", "ได้", "การ", "มี", "ไม่", "ว่า", "จะ", "ให้", "ไป", "มา", "กับ"],
    "ne": ["को", "मा", "र", "छ", "एक", "यो", "लागि", "हो", "बाट", "भएको", "त्यस", "गरे", "छन्", "न", "भने"],
    "lo": ["ຂອງ", "ໃນ", "ແລະ", "ເປັນ", "ທີ່", "ມີ", "ໄດ້", "ຈະ", "ບໍ່", "ກັບ", "ຈາກ", "ເພື່ອ", "ນີ້", "ຫຼື", "ຢູ່"],
}


def lang_token_ids(tok) -> dict[str, list[int]]:
    ids = {}
    for lang, words in LANG_WORDS.items():
        tid = []
        for w in words:
            for cand in (w, " " + w, "▁" + w, "Ġ" + w):
                t = tok.encode(cand, add_special_tokens=False)
                if len(t) == 1:
                    tid.append(int(t[0]))
                    break
        ids[lang] = sorted(set(tid))
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, help="npz path for lm_head weight")
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.float16, device_map="cpu", low_cpu_mem_usage=True
    )
    w = model.lm_head.weight.detach().float().numpy().astype(np.float16)
    tied = bool(getattr(model.config, "tie_word_embeddings", False))
    np.savez_compressed(out, weight=w, tied=np.array([tied]))
    ids = lang_token_ids(tok)
    lang_path = out.with_name(out.stem + "_lang_tokens.json")
    lang_path.write_text(json.dumps(ids, indent=1, ensure_ascii=False))
    print("saved", out, w.shape, "tied", tied)
    for g, t in ids.items():
        print(g, len(t), t[:5])
    print("lang tokens", lang_path)


if __name__ == "__main__":
    main()
