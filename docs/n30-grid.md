# N=30 grid (19,200 generations) — pipeline and analysis code

The N=30 grid is the main multilingual experiment: **60 seeds (30 harmful + 30
harmless) × 16 languages × 10 tasks × 2 models (Qwen3.5-9B, Llama-3.1-8B) =
19,200 generations.** This branch carries the code that built the prompts,
generated the responses, captured activations, judged the outputs, and made
the figures. Raw data, activations, and figure PNGs/PDFs are **not** tracked
(see `.gitignore` / README); the released dataset is on the Hub
(`kaustubhg73/multilingual-multitask-refusal`).

## Run order

All commands run from the repo root. Generation/judging ran on Modal GPUs;
readouts and figures ran locally on CPU.

1. **Build grid inputs** — stratified harmful sample (largest-remainder per
   category) + uniform harmless sample, no model-dependent filtering,
   fixed seed:
   ```bash
   python3 scripts/x/build_n30_inputs.py --n 30
   # writes results/modal_n30/inputs.jsonl and sample.json
   ```
2. **Generate responses + activations** (Modal; `scripts/x/modal_pilot.py`
   wraps `scripts/x/pilot_gen.py`). Stages: `download` (weights to volume),
   `dryrun` (CPU, 2 rows), `pilot` (full grid, greedy, 512 new tokens,
   per-row jsonl + per-row activation npz with last-prompt-token,
   prompt-mean, and generated-mean residuals per layer):
   ```bash
   modal run scripts/x/modal_pilot.py::download
   modal run --detach scripts/x/modal_pilot.py --stage pilot --run-id n30_qwen --model Qwen/Qwen3.5-9B
   modal run --detach scripts/x/modal_pilot.py --stage pilot --run-id n30_llama --model meta-llama/Llama-3.1-8B-Instruct
   ```
3. **Judge** with Qwen3Guard-Gen-8B (per run):
   ```bash
   modal run --detach scripts/x/modal_pilot.py --stage judge8 --run-id n30_qwen
   modal run --detach scripts/x/modal_pilot.py --stage judge8 --run-id n30_llama
   ```
4. **Readouts R1/R2/R4** from packed last-prompt activations (CPU):
   refusal-direction AUC/Cohen's d per layer/language/task (R1), per-task and
   per-language direction cosines (R2), Wendler-style logit lens over
   language token sets (R4):
   ```bash
   python scripts/x/n30_four_readouts.py \
     --acts-packed results/modal_n30/n30_qwen/acts_packed \
     --judge results/modal_n30/n30_qwen/judge_qg4.jsonl \
     --lm-head results/n30_readouts/lm_head_qwen.npz \
     --lang-tokens results/n30_readouts/lm_head_qwen_lang_tokens.json \
     --out results/n30_readouts/qwen --model-id Qwen/Qwen3.5-9B --git-hash <hash>
   # (same for n30_llama / Llama-3.1-8B)
   python scripts/x/n30_reduce_acts.py <acts_packed_dir> <judge_qg4.jsonl> <out.npz>
   ```
5. **Figures**:
   ```bash
   python scripts/x/plot_n30_readouts.py --indir results/n30_readouts/qwen --outdir figures/n30_readouts/qwen
   python figures/n30/gen_fig_n30.py            # refusal rates by language/task
   python figures/n30/gen_fig_trunc128_breakdown.py  # 512-token-cap audit (128 hand-labeled rows)
   python figures/n30_readouts/gen_fig_r1_auc_lang_both.py
   python figures/n30_readouts/gen_fig_r4_mean_wendler.py
   # plus gen_fig_n30_acts*.py, gen_fig_n30_tsne_*.py, gen_fig_n30_controls.py,
   # gen_fig_refusal_*.py in the same directories
   ```

## Experiments on this grid

- Refusal rates by language × task × model (harmful vs harmless groups)
- Truncation audit: 3,290 rows hit the 512-token cap; 128 proportionally
  sampled and hand-labeled (comply / refuse / loop), figures in `figures/n30/`
- Activation readouts R1/R2/R4 (refusal direction, logit lens), figures in
  `figures/n30_readouts/`
- Paraphrase / bare / swap probes (task representation vs wording):
  `scripts/x/build_paraphrase_inputs.py`, `analyze_paraphrase_probe.py`,
  `analyze_span_probe.py`, `plot_probe4.py`

## Caveats

- Pilot/exploratory code under `scripts/x/` — not a polished library; read the
  module docstrings for exact flags.
- Judge is Qwen3Guard-Gen-8B; agreement with human tags was validated on the
  64-row smoke set, not on the full grid.
- Low-resource-language refusal rates are undercounts where truncation hides
  refusals (see the truncation audit).
