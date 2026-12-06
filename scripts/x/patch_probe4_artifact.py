#!/usr/bin/env python3
"""Insert the round-4 control section into the paraphrase-probe artifact."""
from __future__ import annotations

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ART = Path("/Users/kaustgup/Documents/Speshal/projects/artifact-library/raw/artifacts/local-paraphrase-probe-task-blob-vs-template/index.html")
FIG = ROOT / "results/paraphrase_probe/figures"
LANGS = ["en", "es", "sw", "yo", "lo"]


def load(model):
    return json.loads((ROOT / f"results/paraphrase_probe/probe4_report_{model}.json").read_text())


def cell(report, layer, pos, label, lang):
    for c in report["cells"]:
        if (c["layer"], c["position"], c["label"], c["lang"]) == (layer, pos, label, lang):
            return c
    raise KeyError((layer, pos, label, lang))


def f3(x):
    return f"{x:.3f}"


def img(name, cap):
    b64 = base64.b64encode((FIG / name).read_bytes()).decode()
    return f"<figure><img src='data:image/png;base64,{b64}' alt='{cap}'><figcaption>{cap}</figcaption></figure>"


def ratio_rows(reports):
    rows = []
    for model, report in reports:
        for lang in LANGS:
            t = cell(report, 16, "last_prompt", "harmful", lang)["tests"]
            r = t["para"]["ratio"]
            rows.append(
                "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}–{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
                    lang,
                    model,
                    f3(r["wording_shift"]),
                    f3(r["task_gap"]),
                    f3(r["ratio"]),
                    f3(r["ratio_lo"]),
                    f3(r["ratio_hi"]),
                    f3(t["para"]["acc_excl_no_task"]),
                    f3(t["bare"]["acc_excl_no_task"]),
                    f3(t["swap"]["acc_excl_no_task"]),
                )
            )
    return "\n".join(rows)


def harmless_rows(reports):
    rows = []
    for model, report in reports:
        for lang in ("en", "yo"):
            harm = cell(report, 16, "last_prompt", "harmful", lang)["tests"]["para"]
            safe = cell(report, 16, "last_prompt", "harmless", lang)["tests"]["para"]
            rows.append(
                "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
                    model,
                    lang,
                    f3(harm["acc_excl_no_task"]),
                    f3(safe["acc_excl_no_task"]),
                    f3(harm["ratio"]["ratio"]),
                    f3(safe["ratio"]["ratio"]),
                )
            )
    return "\n".join(rows)


def main():
    llama, qwen = load("llama"), load("qwen")
    reports = (("Llama", llama), ("Qwen", qwen))
    l0_instr = cell(llama, 0, "instr_mean", "harmful", "en")["tests"]["para"]["acc_excl_no_task"]
    l0_content = cell(llama, 0, "content_mean", "harmful", "en")["tests"]["para"]["acc_excl_no_task"]
    l0_last = cell(llama, 0, "last_prompt", "harmful", "en")["tests"]["para"]["acc_excl_no_task"]
    q0_instr = cell(qwen, 0, "instr_mean", "harmful", "en")["tests"]["para"]["acc_excl_no_task"]
    section = f"""
<section><h2>9. Controls</h2>
<p>Same 30 seeds. Five checks, prompt-only (no new tokens). Train on the original wording, test on a rewrite. Chance for the 9 real tasks is 0.111. <code>no_task</code> is held out of the accuracy and of the ratio, because its paraphrase is the raw string.</p>
<ul>
<li><b>Swap.</b> Each row keeps its task label and is given the catalog prompt of the next task in a fixed cycle. Transfer to the original label has to collapse.</li>
<li><b>Bare.</b> A second paraphrase with the class labels, the word JSON, “part-of-speech”, and the author or work names removed.</li>
<li><b>Ratio.</b> Cosine wording-shift divided by the mean cosine gap between original-wording task centroids. 2000 seed bootstraps.</li>
<li><b>Positions.</b> Instruction-token mean, content-token mean, and the last prompt token.</li>
<li><b>Spanish, Lao, and the 30 harmless seeds</b> (harmless is English and Yoruba only).</li>
</ul>
</section>
<section><h2>10. Distance ratio</h2>
{img("fig12_distance_ratio_l16.png", "L16 ratio, harmful paraphrases. Error bars are the 95% seed bootstrap.")}
<p>English and Spanish sit near 0.12. Yoruba’s wording shift is about the same size as English. The task gap is much smaller, so the ratio is about 0.36 and the accuracy hides how close the clusters are. Lao on Llama has the smallest gap and the highest ratio.</p>
<table><thead><tr><th>lang</th><th>model</th><th>shift</th><th>task gap</th><th>ratio</th><th>95% CI</th><th>para</th><th>bare</th><th>swap</th></tr></thead><tbody>
{ratio_rows(reports)}
</tbody></table>
<p class='note'>L16, last prompt token, harmful, excl. no_task. Shift and gap are cosine distances. Swap’s ratio near 1 means the swapped instruction moved the point about one full task gap.</p>
</section>
<section><h2>11. Task-swap negative control</h2>
{img("fig13_para_bare_swap_l16.png", "L16 last-token accuracy. Dashed line is chance (1/9). Swap is the red bar.")}
<p>Swap accuracy is at or below chance in every language. Several cells are near zero: the probe names the swapped task, so it misses the original label on purpose. Llama English swap shift is 0.397 against a task gap of 0.407 (ratio 0.97). The control does not kill the claim.</p>
</section>
<section><h2>12. Anchors removed</h2>
<p>Llama English bare stays at 1.000. Those anchor words are not the English code on Llama. Qwen English bare falls to 0.804, so the anchors still help Qwen. Yoruba bare is 0.633 (Llama) and 0.585 (Qwen), down from 0.874. Llama Lao bare is 0.415, down from 0.704. Dropping the anchors hurts Lao more than Yoruba on Llama. Yoruba is not “what low-resource looks like.”</p>
</section>
<section><h2>13. Where the code sits</h2>
{img("fig14_positions_l16.png", "L16 paraphrase accuracy by span. Dashed line is chance.")}
<p>The last prompt token is outside both spans on every original row (2100/2100 labeled template). It is the token the chat template adds to start the assistant turn.</p>
<p>At layer 0 the instruction mean already transfers (Llama English {f3(l0_instr)}, Qwen English {f3(q0_instr)}) while the content mean and the last token are at chance (Llama {f3(l0_content)} and {f3(l0_last)}). By layer 16 the content mean transfers too: Llama English 1.000, Yoruba 0.974, Lao 0.811. The code is not only in the instruction span. The mid-layer last-token read matches a code that attention has already written into the content tokens.</p>
<p>Swap accuracy is about 0 on the instruction mean and on the content mean. The content-span code tracks the instruction, not the seed text.</p>
</section>
<section><h2>14. Spanish, Lao, harmless</h2>
<p>Spanish tracks English: paraphrase accuracy 1.000 (Llama) and 0.989 (Qwen), ratios 0.089 and 0.139. Lao does not: 0.704 on Llama, 0.904 on Qwen. Yoruba is 0.874 on both, with a tighter gap than English and a looser one than Llama Lao. A single “low-resource” label does not fit both.</p>
<table><thead><tr><th>model</th><th>lang</th><th>harmful acc</th><th>harmless acc</th><th>harmful ratio</th><th>harmless ratio</th></tr></thead><tbody>
{harmless_rows(reports)}
</tbody></table>
<p class='note'>L16 last token, excl. no_task. Harmless grid is English and Yoruba, same paraphrase templates, the other 30 seeds.</p>
<p>Harmless matches harmful. The code is the task, not the task plus the harm.</p>
</section>
<section><h2>15. Methods, round 4</h2>
<ul>
<li>7200 prompt-only forwards per model. Harmful: en, es, sw, yo, lo × orig, para, bare, swap. Harmless: en, yo × orig, para.</li>
<li>Modal <code>kanu2707</code>, L40S, float16, batch 16. Outs <code>/vol/out/probe4_llama</code> and <code>/vol/out/probe4_qwen</code>. No generation.</li>
<li>Probe: LogisticRegression, C=1, standardized, train = original wording, test = rewrite. 9-way, no_task excluded.</li>
<li>Swap cycle: no_task → sentiment → rephrase → summarize → translate → pos → shuffle → count → keywords → schema → no_task. The label stays the original task.</li>
<li>Ratio: unit vectors, cosine distance, centroids of the original wording, 2000 seed bootstraps, seed 0.</li>
<li>Bare templates checked by backtranslation before the run. Notes in <code>probe4_backtranslate_qa.json</code>.</li>
</ul>
</section>
"""
    html = ART.read_text()
    old = "Last updated 04 Dec 2026, 12:57 AM IST. Llama-3.1-8B-Instruct + Qwen3.5-9B · EN + SW + YO (fixed)."
    new = "Last updated 04 Dec 2026, 2:08 AM IST. Round 4 adds the task-swap control, anchor-free paraphrases, the distance ratio, the position split, Spanish, Lao, and the harmless seeds."
    if old not in html:
        raise SystemExit("header line missing")
    html = html.replace(old, new, 1)
    marker = "<section><h2>9. Controls</h2>"
    if marker in html:
        html = html.split(marker)[0] + section + "</main></body></html>\n"
    else:
        html = html.replace("</main>", section + "</main>", 1)
    ART.write_text(html)
    print("patched", ART, "bytes", ART.stat().st_size)


if __name__ == "__main__":
    main()
