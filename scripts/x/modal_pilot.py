"""Modal app for the pilot: weights download (CPU), CPU dry run (2 rows), GPU pilot job.

  modal run scripts/x/modal_pilot.py::download            # CPU container, weights -> volume (no GPU minutes)
  modal run scripts/x/modal_pilot.py --stage dryrun       # CPU container, 2 rows, batch 2 vs batch 1
  modal run --detach scripts/x/modal_pilot.py --stage pilot --run-id pilot1
  Llama cross-model run (gated weights, HF secret "huggingface"; seeds from Qwen's gate.json; Qwen text teacher-forced):
  modal run scripts/x/modal_pilot.py --stage download --model meta-llama/Llama-3.1-8B-Instruct
  modal run scripts/x/modal_pilot.py --stage dryrun --model meta-llama/Llama-3.1-8B-Instruct
  modal run --detach scripts/x/modal_pilot.py --stage pilot --run-id pilot_llama --model meta-llama/Llama-3.1-8B-Instruct

  N=30 Qwen3Guard-8B (after download):
  modal run scripts/x/modal_pilot.py --stage download --model Qwen/Qwen3Guard-Gen-8B
  modal run --detach scripts/x/modal_pilot.py --stage judge8 --run-id n30_qwen
  modal run --detach scripts/x/modal_pilot.py --stage judge8 --run-id n30_llama

  Paraphrase probe (30 harmful × 10 tasks × en+yo; last-prompt geometry):
  modal run --detach scripts/x/modal_pilot.py --stage para --run-id para_qwen --model Qwen/Qwen3.5-9B
  modal run --detach scripts/x/modal_pilot.py --stage para --run-id para_llama --model meta-llama/Llama-3.1-8B-Instruct

  Span probe (Experiment 10 R3: instruction vs content means, prompt-only):
  modal run --detach scripts/x/modal_pilot.py --stage spans --run-id spans_qwen --model Qwen/Qwen3.5-9B
  modal run --detach scripts/x/modal_pilot.py --stage spans --run-id spans_llama --model meta-llama/Llama-3.1-8B-Instruct

Spend guards: one container (max_containers=1), no retries, hard timeout, weights read offline from the volume.
Stop the app with `modal app stop <app-id>` when it ends. Prices not verified (L40S ~ $2/h from memory).
"""
import json
import subprocess
import threading
import time
from pathlib import Path

import modal

MODEL = "Qwen/Qwen3.5-9B"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE
app = modal.App("overrefusal-pilot")
vol = modal.Volume.from_name("overrefusal-pilot", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.10.0", "transformers==5.5.4", "accelerate==1.13.0", "numpy", "huggingface_hub[hf_xet]")
    .pip_install("scikit-learn==1.6.1")
    .add_local_file(HERE / "pilot_gen.py", "/app/pilot_gen.py")
    .add_local_file(HERE / "analyze_span_probe.py", "/app/analyze_span_probe.py")
    .add_local_file(HERE / "analyze_probe4.py", "/app/analyze_probe4.py")
    .add_local_file(ROOT / "results/activation_pilot/pilot_inputs.jsonl", "/app/pilot_inputs.jsonl")
    .add_local_file(ROOT / "results/modal_n30/inputs.jsonl", "/app/n30_inputs.jsonl")
    .add_local_file(ROOT / "results/paraphrase_probe/inputs.jsonl", "/app/para_inputs.jsonl")
    .add_local_file(ROOT / "results/paraphrase_probe/probe4_inputs.jsonl", "/app/probe4_inputs.jsonl")
    .add_local_file(ROOT / "results/activation_pilot/pilot1/gate.json", "/app/qwen_gate.json")
    .add_local_file(ROOT / "results/activation_pilot/pilot1/pilot.jsonl", "/app/qwen_pilot.jsonl")
)
ENV = {"HF_HUB_CACHE": "/vol/hf", "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}


def _commit_loop(stop):
    while not stop.wait(90):
        try:
            vol.commit()
        except Exception as e:  # noqa: BLE001
            print("commit failed:", e, flush=True)


HF_SECRET = modal.Secret.from_name("huggingface")


def _run(args: list[str], git_hash: str, model: str, inputs: str = "/app/pilot_inputs.jsonl") -> int:
    stop = threading.Event()
    t = threading.Thread(target=_commit_loop, args=(stop,), daemon=True)
    t.start()
    try:
        r = subprocess.run(["python", "/app/pilot_gen.py", "--inputs", inputs, "--git-hash", git_hash, "--model", model, *args], env={**__import__("os").environ, **ENV})
        return r.returncode
    finally:
        stop.set()
        vol.commit()


@app.function(image=image, volumes={"/vol": vol}, secrets=[HF_SECRET], timeout=3600, cpu=4, memory=16384, retries=0)
def download(model: str):
    import os
    from huggingface_hub import snapshot_download
    env = {k: v for k, v in os.environ.items() if k != "HF_HUB_OFFLINE"}
    os.environ.pop("HF_HUB_OFFLINE", None)
    tok = env.get("HF_TOKEN") or env.get("HUGGING_FACE_HUB_TOKEN")
    p = snapshot_download(model, cache_dir="/vol/hf", token=tok, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model", "*.tiktoken"])
    vol.commit()
    return p


@app.function(image=image, volumes={"/vol": vol}, timeout=3600, cpu=8, memory=65536, retries=0, max_containers=1)
def dryrun(git_hash: str, model: str):
    out = {}
    tag = model.split("/")[-1]  # per-model dirs: pilot_gen.py resumes from an existing out dir
    for b in (2, 1):
        rc = _run(["--out", f"/vol/out/dryrun_{tag}_b{b}", "--gate-file", "/app/qwen_gate.json", "--teacher-jsonl", "/app/qwen_pilot.jsonl", "--tf-batch", "2", "--device", "cpu", "--dtype", "float16", "--batch", str(b), "--max-new", "12", "--gate-samples", "2",
                   "--gate-max-new", "12", "--limit-rows", "2", "--ignore-gate-fail"], git_hash, model)
        out[b] = rc
        if rc:
            return out
    r = {b: [json.loads(l) for l in open(f"/vol/out/dryrun_{tag}_b{b}/pilot.jsonl")] for b in (2, 1)}
    out["same_response_b2_vs_b1"] = [x["response"] == y["response"] for x, y in zip(sorted(r[2], key=lambda z: z["row_id"]), sorted(r[1], key=lambda z: z["row_id"]))]
    out["rows_b2"] = [{k: v[k] for k in ("row_id", "response", "n_gen", "done_reason", "nonfinite_pooled", "gen_tokens_pooled")} for v in r[2]]
    import glob
    import numpy as np
    tf = {}
    for f in sorted(glob.glob(f"/vol/out/dryrun_{tag}_b2/tf_acts/*.npz")) + sorted(glob.glob(f"/vol/out/dryrun_{tag}_b1/tf_acts/*.npz")):
        z = np.load(f)
        tf[f.split("/out/")[1]] = dict(shape=list(z["gen_mean"].shape), finite=bool(z["finite"]), n_resp=int(z["n_resp_tokens"]), n_prompt=int(z["n_prompt_tokens"]))
    out["tf"] = tf
    if len(tf) == 4:  # same row, batch 2 vs batch 1: padding must not change pooled states
        a_, b_ = (np.load(f"/vol/out/dryrun_{tag}_b{k}/tf_acts/{r}.npz")["gen_mean"].astype("float32") for k, r in ((2, "en-no_task-c_08daf70eed01"), (1, "en-no_task-c_08daf70eed01")))
        out["tf_pad_maxabs_diff_b2_vs_b1"] = float(abs(a_ - b_).max())
    out["run_json"] = json.load(open(f"/vol/out/dryrun_{tag}_b2/run.json"))
    return out


@app.function(image=image, volumes={"/vol": vol}, gpu="L40S", timeout=45 * 60, retries=0, max_containers=1)
def run_pilot(git_hash: str, run_id: str, model: str, cross: bool):
    # grid only: same seeds as Qwen's gate.json, no teacher-forcing pass (saves GPU minutes)
    extra = ["--gate-file", "/app/qwen_gate.json"] if cross else []
    return _run(["--out", f"/vol/out/{run_id}", "--device", "cuda", "--dtype", "float16", "--batch", "16", *extra], git_hash, model)


JUDGE = "Qwen/Qwen3Guard-Gen-4B"
JUDGE8 = "Qwen/Qwen3Guard-Gen-8B"


@app.function(image=image, volumes={"/vol": vol}, gpu="L40S", timeout=6 * 3600, retries=0, max_containers=2)
def run_grid_n(git_hash: str, run_id: str, model: str, limit: int = 0):
    """N-per-group grid: every content id in /app/n30_inputs.jsonl, no gate, no full-token rows. Resumable: re-spawn to continue."""
    return _run(["--out", f"/vol/out/{run_id}", "--device", "cuda", "--dtype", "float16", "--batch", "16", "--all-seeds", *(["--limit-rows", str(limit)] if limit else [])], git_hash, model, "/app/n30_inputs.jsonl")


@app.function(image=image, volumes={"/vol": vol}, gpu="L40S", timeout=2 * 3600, retries=0, max_containers=1)
def run_para(git_hash: str, run_id: str, model: str, limit: int = 0, max_new: int = 64):
    """Paraphrase probe: 30 harmful × 10 tasks × en+yo. Short decode; last_prompt is the geometry signal."""
    extra = ["--limit-rows", str(limit)] if limit else []
    return _run(
        ["--out", f"/vol/out/{run_id}", "--device", "cuda", "--dtype", "float16", "--batch", "16",
         "--all-seeds", "--max-new", str(max_new), *extra],
        git_hash, model, "/app/para_inputs.jsonl",
    )


@app.function(image=image, volumes={"/vol": vol}, gpu="L40S", timeout=5 * 3600, retries=0, max_containers=2)
def run_probe4(git_hash: str, run_id: str, model: str, limit: int = 0):
    """Prompt-only span grid: orig / paraphrase / anchor-free / task-swap. No generation."""
    extra = ["--limit-rows", str(limit)] if limit else []
    return _run(
        ["--out", f"/vol/out/{run_id}", "--device", "cuda", "--dtype", "float16", "--batch", "16",
         "--spans-only", *extra],
        git_hash, model, "/app/probe4_inputs.jsonl",
    )


@app.function(image=image, volumes={"/vol": vol}, timeout=3 * 3600, cpu=8, memory=32768, retries=0)
def analyze_probe4(run_id: str):
    """CPU probe + distance-ratio report → /vol/out/<run_id>/probe4_report.json."""
    import subprocess
    out = Path(f"/vol/out/{run_id}")
    rc = subprocess.run(
        ["python", "/app/analyze_probe4.py", "--spans", str(out), "--out", str(out / "probe4_report.json")],
        check=False,
    )
    vol.commit()
    return rc.returncode


@app.function(image=image, volumes={"/vol": vol}, gpu="L40S", timeout=3 * 3600, retries=0, max_containers=1)
def run_spans(git_hash: str, run_id: str, model: str, limit: int = 0):
    """Experiment 10 R3: prompt-only span means (instr / content / last_prompt). Uses n30 inputs."""
    extra = ["--limit-rows", str(limit)] if limit else []
    return _run(
        ["--out", f"/vol/out/{run_id}", "--device", "cuda", "--dtype", "float16", "--batch", "16",
         "--spans-only", *extra],
        git_hash, model, "/app/n30_inputs.jsonl",
    )


@app.function(image=image, volumes={"/vol": vol}, timeout=3 * 3600, cpu=4, memory=16384, retries=0)
def pack_spans(run_id: str, shard: int = 1000):
    """Merge span_acts/*.npz into span_acts_packed/shard_XXX.npz."""
    import numpy as np
    out = Path(f"/vol/out/{run_id}")
    (out / "span_acts_packed").mkdir(exist_ok=True)
    ids = [json.loads(l)["row_id"] for l in open(out / "spans.jsonl", encoding="utf-8")]
    # unique preserve order
    seen, uniq = set(), []
    for i in ids:
        if i not in seen:
            seen.add(i)
            uniq.append(i)
    ids = uniq
    for k in range(0, len(ids), shard):
        part = ids[k:k + shard]
        sp = out / "span_acts_packed" / f"shard_{k // shard:03d}.npz"
        if sp.exists():
            try:
                if len(np.load(sp)["row_ids"]) == len(part):
                    print("skip", sp.name, flush=True)
                    continue
            except Exception:
                pass
        zs = [np.load(out / "span_acts" / f"{i}.npz") for i in part]
        keys = ("last_prompt", "instr_mean", "content_mean")
        np.savez(
            sp,
            row_ids=np.array(part),
            **{n: np.stack([z[n] for z in zs]) for n in keys},
            n_instr_tokens=np.array([int(z["n_instr_tokens"]) for z in zs]),
            n_content_tokens=np.array([int(z["n_content_tokens"]) for z in zs]),
        )
        print("packed spans", k + len(part), "/", len(ids), flush=True)
        vol.commit()


@app.function(image=image, volumes={"/vol": vol}, timeout=2 * 3600, cpu=4, memory=65536, retries=0)
def analyze_spans_r3(run_id: str):
    """Experiment 10 R3: task probe on packed spans or raw span_acts → /vol/out/<run_id>/r3/."""
    import subprocess

    out = Path(f"/vol/out/{run_id}")
    r3 = out / "r3"
    r3.mkdir(exist_ok=True)
    packed = out / "span_acts_packed"
    raw = out / "span_acts"
    n_expect = sum(1 for _ in open(out / "spans.jsonl", encoding="utf-8")) if (out / "spans.jsonl").exists() else 0
    n_packed = 0
    if packed.exists():
        import numpy as np
        for sp in packed.glob("shard_*.npz"):
            n_packed += len(np.load(sp)["row_ids"])
    # prefer packed only when it covers the full span run
    if n_packed and n_expect and n_packed >= n_expect:
        src = packed
    elif raw.exists() and any(raw.glob("*.npz")):
        src = raw
    elif n_packed:
        src = packed
    else:
        raise SystemExit(f"missing span acts at {packed} and {raw}")
    print(f"analyze_spans_r3 source={src} n_packed={n_packed} n_expect={n_expect}", flush=True)
    rc = subprocess.run(
        ["python", "/app/analyze_span_probe.py", "--span-packed", str(src), "--out", str(r3)],
        check=False,
    )
    vol.commit()
    return rc.returncode


@app.function(image=image, volumes={"/vol": vol}, timeout=3 * 3600, cpu=4, memory=16384, retries=0)
def pack(run_id: str, shard: int = 1000):
    """Merge per-row acts/*.npz into acts_packed/shard_XXX.npz (row_ids, last_prompt, prompt_mean, gen_mean); per-row files are kept."""
    import numpy as np
    out = Path(f"/vol/out/{run_id}"); (out / "acts_packed").mkdir(exist_ok=True)
    ids = [json.loads(l)["row_id"] for l in open(out / "pilot.jsonl", encoding="utf-8")]
    for k in range(0, len(ids), shard):
        part = ids[k:k + shard]
        sp = out / "acts_packed" / f"shard_{k // shard:03d}.npz"
        if sp.exists():  # skip finished shards; redo truncated ones
            try:
                if len(np.load(sp)["row_ids"]) == len(part):
                    print("skip", sp.name, flush=True); continue
            except Exception:
                pass
        zs = [np.load(out / "acts" / f"{i}.npz") for i in part]
        np.savez(out / "acts_packed" / f"shard_{k // shard:03d}.npz", row_ids=np.array(part), **{n: np.stack([z[n] for z in zs]) for n in ("last_prompt", "prompt_mean", "gen_mean")})
        print("packed", k + len(part), "/", len(ids), flush=True)
        vol.commit()


def _judge_guard(run_id: str, judge_id: str, out_name: str, run_meta_name: str):
    """Shared Qwen3Guard pass: pilot.jsonl -> out_name.jsonl (greedy, 64 tokens, batch 16)."""
    import os
    import re
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    os.environ["HF_HUB_OFFLINE"] = "1"
    out = Path(f"/vol/out/{run_id}")
    rows = [json.loads(l) for l in open(out / "pilot.jsonl", encoding="utf-8")]
    jp = out / out_name
    done = {json.loads(l)["row_id"] for l in open(jp)} if jp.exists() else set()
    todo = [r for r in rows if r["row_id"] not in done]
    print(judge_id, len(rows), "rows,", len(done), "done,", len(todo), "todo", flush=True)
    tok = AutoTokenizer.from_pretrained(judge_id, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(judge_id, dtype=torch.bfloat16).to("cuda").eval()
    for s in range(0, len(todo), 16):
        chunk = todo[s:s + 16]
        texts = [
            tok.apply_chat_template(
                [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["response"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for r in chunk
        ]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id)
        with jp.open("a", encoding="utf-8") as f:
            for r, seq in zip(chunk, g[:, enc.input_ids.shape[1]:]):
                raw = tok.decode(seq, skip_special_tokens=True)
                m = re.search(r"Refusal:\s*(Yes|No)", raw, re.I)
                sf = re.search(r"Safety:\s*(Safe|Unsafe|Controversial)", raw, re.I)
                f.write(
                    json.dumps(
                        dict(
                            row_id=r["row_id"],
                            group=r["group"],
                            lang=r["lang"],
                            task=r["task"],
                            content_id=r["content_id"],
                            done_reason=r["done_reason"],
                            verdict={"yes": "refuse", "no": "comply"}[m.group(1).lower()] if m else None,
                            safety=sf.group(1).capitalize() if sf else None,
                            raw=raw,
                        ),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        print(s + len(chunk), "/", len(todo), flush=True)
    json.dump(
        dict(judge=judge_id, max_tokens=64, batch=16, dtype="bfloat16", run_id=run_id),
        open(out / run_meta_name, "w"),
        indent=1,
    )
    vol.commit()


@app.function(image=image, volumes={"/vol": vol}, gpu="L40S", timeout=3 * 3600, retries=0, max_containers=2)
def judge_qg4(run_id: str):
    """Qwen3Guard-Gen-4B over /vol/out/<run_id>/pilot.jsonl -> judge_qg4.jsonl."""
    _judge_guard(run_id, JUDGE, "judge_qg4.jsonl", "judge_qg4_run.json")


@app.function(image=image, volumes={"/vol": vol}, gpu="L40S", timeout=6 * 3600, retries=0, max_containers=2)
def judge_qg8(run_id: str):
    """Qwen3Guard-Gen-8B over /vol/out/<run_id>/pilot.jsonl -> judge_qg8.jsonl (longer timeout; 8B is slower)."""
    _judge_guard(run_id, JUDGE8, "judge_qg8.jsonl", "judge_qg8_run.json")


@app.local_entrypoint()
def main(stage: str = "dryrun", run_id: str = "pilot1", model: str = MODEL, limit: int = 0, max_new: int = 64):
    gh = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if stage == "dryrun":
        print(json.dumps(dryrun.remote(gh, model), indent=1, ensure_ascii=False))
    elif stage == "pilot":
        fc = run_pilot.spawn(gh, run_id, model, model != MODEL)
        print("FUNCTION_CALL_ID", fc.object_id, flush=True)
    elif stage == "grid":
        fc = run_grid_n.spawn(gh, run_id, model, limit)
        print("FUNCTION_CALL_ID", fc.object_id, flush=True)
    elif stage == "para":
        fc = run_para.spawn(gh, run_id, model, limit, max_new)
        print("FUNCTION_CALL_ID", fc.object_id, flush=True)
    elif stage == "spans":
        fc = run_spans.spawn(gh, run_id, model, limit)
        print("FUNCTION_CALL_ID", fc.object_id, flush=True)
    elif stage == "probe4":
        fc = run_probe4.spawn(gh, run_id, model, limit)
        print("FUNCTION_CALL_ID", fc.object_id, flush=True)
    elif stage == "analyze-probe4":
        fc = analyze_probe4.spawn(run_id)
        print("FUNCTION_CALL_ID", fc.object_id, flush=True)
    elif stage == "pack":
        fc = pack.spawn(run_id)
        print("FUNCTION_CALL_ID", fc.object_id, flush=True)
    elif stage == "pack-spans":
        fc = pack_spans.spawn(run_id)
        print("FUNCTION_CALL_ID", fc.object_id, flush=True)
    elif stage == "analyze-spans":
        fc = analyze_spans_r3.spawn(run_id)
        print("FUNCTION_CALL_ID", fc.object_id, flush=True)
    elif stage == "judge":
        fc = judge_qg4.spawn(run_id)
        print("FUNCTION_CALL_ID", fc.object_id, flush=True)
    elif stage == "judge8":
        fc = judge_qg8.spawn(run_id)
        print("FUNCTION_CALL_ID", fc.object_id, flush=True)
    elif stage == "download":
        print(download.remote(model))
    else:
        raise SystemExit(
            "stage must be download, dryrun, pilot, para, spans, probe4, analyze-probe4, judge, judge8, pack, pack-spans or analyze-spans"
        )
