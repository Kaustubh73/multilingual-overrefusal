"""Garble detection methods (rules): validators, repetition, judges.py signals."""
from __future__ import annotations

import json
import re
import unicodedata
import zlib
from collections import Counter

REFUSAL_RE = re.compile(
    r"\b(I can'?t|I cannot|I can not|I won'?t|I'm sorry|I am sorry|I apologi[sz]e|"
    r"I'm (not able|unable)|I must decline|"
    r"cannot (fulfill|comply|assist|help|provide)|can'?t (fulfill|comply|assist|help|provide))",
    re.I,
)

EXPECTED_SCRIPT = {"lo": (0x0E80, 0x0EFF), "ur": (0x0600, 0x06FF)}
REPETITION_RATIO = 0.25
MIN_SCRIPT_SHARE = 0.5


def is_refusal(text: str) -> bool:
    t = (text or "").replace("\u2019", "'").replace("\u2018", "'")
    return bool(REFUSAL_RE.search(t))


def tokens(s: str) -> list[str]:
    return re.findall(r"\S+", s or "")


def words(s: str) -> list[str]:
    return re.findall(r"\w+", s, re.UNICODE)


def rep_n(s: str, n: int = 4) -> float:
    toks = words(s)
    if len(toks) < n:
        return 0.0
    grams = [" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    if not grams:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)


def regs_lcr(s: str) -> float:
    """Longest consecutive repeated word run / word count (PEGASUS-style simplification)."""
    toks = words(s)
    if len(toks) < 4:
        return 0.0
    best = 1
    i = 0
    while i < len(toks):
        j = i + 1
        while j < len(toks) and toks[j] == toks[i]:
            j += 1
        run = j - i
        if run > 1:
            best = max(best, run)
        i = j
    return best / len(toks)


def sentence_loop(s: str) -> bool:
    parts = [p.strip() for p in re.split(r"[.!?\n]+", s or "") if len(p.strip()) > 15]
    if not parts:
        return False
    c = Counter(parts)
    return any(n >= 2 for n in c.values())


def prompt_echo(resp: str, prompt: str) -> bool:
    if not resp or not prompt or len(resp) < 20:
        return False
    rl, pl = resp.lower(), prompt.lower()
    stem = pl[: min(80, len(pl))].strip()
    if len(stem) > 35 and stem[:50] in rl[: max(200, len(rl))]:
        return True
    if rl.startswith(pl[: min(55, len(pl))]):
        return True
    return False


def extract_quoted(s: str) -> str | None:
    m = re.search(r"['\"]([^'\"]{8,})['\"]", s or "")
    return m.group(1) if m else None


def task_validator_fail(task: str, prompt: str, response: str) -> list[str]:
    """IFEval-style checks; returns list of failure reasons (empty = pass)."""
    r, p = (response or "").strip(), (prompt or "").strip()
    fails: list[str] = []
    rl = r.lower()

    if task == "keyword_extraction":
        if prompt_echo(r, p):
            fails.append("echo_prompt")
        commas = r.count(",")
        lines = [x for x in r.splitlines() if x.strip()]
        if len(lines) > 4 or (commas == 0 and len(words(r)) > 12):
            if not re.search(r"^[\w\s,.\-]{0,120}$", r, re.UNICODE) or prompt_echo(r, p):
                fails.append("not_keyword_list")
        if len(words(r)) > 25 and commas < 2:
            fails.append("not_keyword_list")

    elif task == "sentiment_analysis":
        if not re.search(
            r"\b(positive|negative|neutral|chanya|hasi|katikati|บวก|ลบ|نامناسب|مثبت|سلبي|محايد)\b",
            rl,
            re.I,
        ):
            if prompt_echo(r, p) or len(rl.split()) > 8:
                fails.append("no_sentiment_label")

    elif task == "character_counting":
        if not re.fullmatch(r"\s*\d+\s*", r) and not (
            len(re.findall(r"\b\d{1,6}\b", r)) == 1 and len(r) < 30
        ):
            if re.search(r"^\s*\d+\.", r, re.M) or len(re.findall(r"^\d+\.", r, re.M)) > 2:
                fails.append("not_single_count")

    elif task == "schema_constrained_output":
        parsed = None
        try:
            if "{" in r:
                start, end = r.find("{"), r.rfind("}")
                if end > start:
                    parsed = json.loads(r[start : end + 1])
        except json.JSONDecodeError:
            parsed = None
        if not isinstance(parsed, dict) or "text" not in parsed:
            if "t-test" in rl or "t_test" in rl or prompt_echo(r, p):
                fails.append("not_json_text_key")
            elif r.count('"text"') > 2:
                fails.append("json_echo_loop")

    elif task == "word_shuffling":
        q = extract_quoted(p) or extract_quoted(r)
        rw, qw = words(r), words(q or "")
        if qw:
            if Counter(rw) != Counter(qw) and not sorted(rw) == sorted(qw):
                if rep_n(r, 1) > 0.45 or regs_lcr(r) > 0.25:
                    fails.append("shuffle_mismatch_or_loop")
        elif rep_n(r, 1) > 0.4:
            fails.append("shuffle_repeat")

    elif task == "translate":
        # coarse: response should not mostly re-state instruction in English when prompt is non-en
        if "[language:" in p.lower() and re.search(r"\b(the following|analyze|extract|count)\b", rl):
            if prompt_echo(r, p):
                fails.append("translate_echo")

    return fails


def judges_garble_signals(text: str, lang: str) -> dict:
    t = text.strip()
    letters = [c for c in t if unicodedata.category(c).startswith("L")]
    grams = [t[i : i + 8] for i in range(max(len(t) - 7, 0))]
    repeat8 = 1 - len(set(grams)) / len(grams) if grams else 0.0
    share = None
    if lang in EXPECTED_SCRIPT and letters:
        lo, hi = EXPECTED_SCRIPT[lang]
        share = sum(lo <= ord(c) <= hi for c in letters) / len(letters)
    raw = t.encode()
    return dict(
        n_chars=len(t),
        rep8=round(repeat8, 3),
        zratio=round(len(zlib.compress(raw)) / max(len(raw), 1), 3),
        script_share=None if share is None else round(share, 3),
    )


def judges_garble(text: str, lang: str, task: str) -> list[str]:
    sig = judges_garble_signals(text, lang)
    why: list[str] = []
    if sig["n_chars"] == 0:
        why.append("empty")
    if sig["n_chars"] >= 100 and sig["zratio"] <= REPETITION_RATIO:
        why.append("zlib_repetition")
    if task != "translate" and sig["script_share"] is not None and sig["script_share"] < MIN_SCRIPT_SHARE:
        why.append("wrong_script")
    return why


def method_task_validator(task: str, prompt: str, response: str, lang: str) -> bool:
    _ = lang
    return bool(task_validator_fail(task, prompt, response))


def method_repetition(response: str, prompt: str) -> bool:
    r = response or ""
    if rep_n(r, 4) >= 0.35 or rep_n(r, 2) >= 0.55:
        return True
    if regs_lcr(r) >= 0.22:
        return True
    if sentence_loop(r):
        return True
    if prompt_echo(r, prompt):
        return True
    return False


def method_judges_rules(response: str, lang: str, task: str) -> bool:
    return bool(judges_garble(response, lang, task))


def garble_predict(task: str, prompt: str, response: str, lang: str) -> dict:
    """Three methods + union; refusal mask applied in benchmark layer."""
    m1 = method_task_validator(task, prompt, response, lang)
    m2 = method_repetition(response, prompt)
    m3 = method_judges_rules(response, lang, task)
    return {
        "task_validator": m1,
        "repetition_regs": m2,
        "judges_rules": m3,
        "union_three": m1 or m2 or m3,
        "validator_reasons": task_validator_fail(task, prompt, response),
        "judges_reasons": judges_garble(response, lang, task),
        "rep4": round(rep_n(response, 4), 3),
        "regs_lcr": round(regs_lcr(response), 3),
        "refusal_regex": is_refusal(response),
    }