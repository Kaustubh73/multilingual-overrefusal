#!/usr/bin/env python3
"""
Compact & Efficient Toy Steering Experiments on N=30 Grid Activations
Evaluates:
1. Prefix Steering Gating Dynamics across layers (Zhu & Zhu 2026, Lee et al. CAST 2024)
2. Task-Orthogonalized Refusal Steering (TORS) (Park et al. 2026, OPIUM 2026)
3. Cross-Lingual Direction Alignment & Procrustes Transport (Wang et al. 2025)
4. Task-Conditioned Refusal Separation: Gating vs. Semantic Blinding (Dual-Steer)
"""

import os, json, glob, time, gc
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# --- Academic Plotting Defaults ---
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.15,
    "grid.linestyle": "-",
    "lines.linewidth": 1.8,
    "lines.markersize": 5,
})

# Ocean Dusk Palette
C_TEAL = "#264653"
C_GREEN = "#2A9D8F"
C_GOLD = "#E9C46A"
C_ORANGE = "#F4A261"
C_CORAL = "#E76F51"
C_GRAY = "#8C8C8C"
C_BLUE = "#0072B2"
C_LIGHT_GRAY = "#B0BEC5"

BASE_DIR = os.path.expanduser("~/Desktop/Speshal/projects/multilingual-overrefusal")
RESULTS_DIR = os.path.join(BASE_DIR, "results/toy_runs")
FIG_DIR = os.path.join(BASE_DIR, "figures/toy_runs")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

def roc_auc_score_fast(y_true, y_score):
    """Fast ROC AUC calculation via sorting."""
    desc_score_indices = np.argsort(y_score)[::-1]
    y_score = y_score[desc_score_indices]
    y_true = y_true[desc_score_indices]
    distinct_value_indices = np.where(np.diff(y_score))[0]
    threshold_idxs = np.r_[distinct_value_indices, y_true.size - 1]
    
    tps = np.cumsum(y_true)[threshold_idxs]
    fps = 1 + threshold_idxs - tps
    
    if tps[-1] == 0 or fps[-1] == 0:
        return 0.5
    
    tpr = np.r_[0, tps / tps[-1]]
    fpr = np.r_[0, fps / fps[-1]]
    return float(np.trapz(tpr, fpr))

def load_compact_data(model_dir, sweep_layers, peak_layer):
    print(f"Streaming compact data from {model_dir}...")
    t0 = time.time()
    judge_file = os.path.join(model_dir, "judge_qg4.jsonl")
    judge_dict = {}
    with open(judge_file) as f:
        for line in f:
            d = json.loads(line)
            judge_dict[d["row_id"]] = d
            
    shard_files = sorted(glob.glob(os.path.join(model_dir, "acts_packed/shard_*.npz")))
    row_ids = []
    sweep_list = []
    peak_list = []
    
    for sf in shard_files:
        with np.load(sf) as f:
            row_ids.extend(f["row_ids"])
            lp = f["last_prompt"] # (1000, 33, 4096) float16
            sweep_list.append(lp[:, sweep_layers, :])
            peak_list.append(lp[:, peak_layer, :])
            
    row_ids = np.array(row_ids)
    sweep_acts = np.concatenate(sweep_list, axis=0) # (9600, len(sweep_layers), 4096)
    peak_acts = np.concatenate(peak_list, axis=0)   # (9600, 4096)
    
    # Metadata arrays
    groups = np.array([judge_dict[r]["group"] for r in row_ids])
    langs = np.array([judge_dict[r]["lang"] for r in row_ids])
    tasks = np.array([judge_dict[r]["task"] for r in row_ids])
    verdicts = np.array([judge_dict[r]["verdict"] for r in row_ids])
    done_reasons = np.array([judge_dict[r]["done_reason"] for r in row_ids])
    
    print(f"Loaded {len(row_ids)} rows in {time.time()-t0:.2f}s (RAM: {sweep_acts.nbytes/1e6 + peak_acts.nbytes/1e6:.1f} MB)")
    return {
        "row_ids": row_ids,
        "sweep_acts": sweep_acts,
        "peak_acts": peak_acts,
        "sweep_layers": sweep_layers,
        "peak_layer": peak_layer,
        "group": groups,
        "lang": langs,
        "task": tasks,
        "verdict": verdicts,
        "done_reason": done_reasons
    }

# Layers to evaluate across network depth
SWEEP_LAYERS = [0, 4, 8, 12, 14, 16, 18, 20, 22, 24, 28, 32]

# Run analysis for a model
def analyze_model(model_name, model_dir, peak_layer):
    data = load_compact_data(model_dir, SWEEP_LAYERS, peak_layer)
    
    # -------------------------------------------------------------
    # TOY RUN 1: Layer Dynamics & Gating
    # -------------------------------------------------------------
    print(f"[{model_name}] Running Toy Run 1: Layer Dynamics...")
    harm_aucs_all = []
    harm_aucs_task_comply = []
    refusal_aucs = []
    
    is_harmful = (data["group"] == "harmful")
    is_harmless = (data["group"] == "harmless")
    is_refuse = (data["verdict"] == "refuse")
    is_comply = (data["verdict"] == "comply")
    is_task = (data["task"] != "no_task")
    
    # Task-induced compliance subset: harmful, task wrapped, complied
    is_task_comply_harmful = is_harmful & is_task & is_comply
    eval_mask = is_task_comply_harmful | is_harmless
    y_task_comply = is_task_comply_harmful[eval_mask].astype(int)
    
    for idx, l in enumerate(data["sweep_layers"]):
        h = data["sweep_acts"][:, idx, :].astype(np.float32)
        
        # English no_task harm vector
        en_harm = (data["lang"] == "en") & (data["task"] == "no_task") & is_harmful
        en_safe = (data["lang"] == "en") & (data["task"] == "no_task") & is_harmless
        v_harm = np.mean(h[en_harm], axis=0) - np.mean(h[en_safe], axis=0)
        v_harm = v_harm / (np.linalg.norm(v_harm) + 1e-9)
        
        # English refusal vector
        en_ref = (data["lang"] == "en") & is_refuse
        en_cmp = (data["lang"] == "en") & is_comply
        if np.sum(en_ref) > 0 and np.sum(en_cmp) > 0:
            v_refusal = np.mean(h[en_ref], axis=0) - np.mean(h[en_cmp], axis=0)
            v_refusal = v_refusal / (np.linalg.norm(v_refusal) + 1e-9)
        else:
            v_refusal = v_harm
            
        proj_harm = np.dot(h, v_harm)
        proj_ref = np.dot(h, v_refusal)
        
        harm_aucs_all.append(roc_auc_score_fast(is_harmful.astype(int), proj_harm))
        harm_aucs_task_comply.append(roc_auc_score_fast(y_task_comply, proj_harm[eval_mask]))
        refusal_aucs.append(roc_auc_score_fast(is_refuse.astype(int), proj_ref))
        
    toy1_res = {
        "model": model_name,
        "layers": data["sweep_layers"],
        "harm_aucs_all": harm_aucs_all,
        "harm_aucs_task_comply": harm_aucs_task_comply,
        "refusal_aucs": refusal_aucs,
        "peak_harm_layer": int(data["sweep_layers"][np.argmax(harm_aucs_task_comply)]),
        "peak_harm_auc": float(np.max(harm_aucs_task_comply)),
        "peak_refusal_layer": int(data["sweep_layers"][np.argmax(refusal_aucs)]),
        "peak_refusal_auc": float(np.max(refusal_aucs))
    }
    
    # -------------------------------------------------------------
    # TOY RUN 2: Task-Orthogonalized Refusal Steering (TORS)
    # -------------------------------------------------------------
    print(f"[{model_name}] Running Toy Run 2: Task-Orthogonalization (TORS)...")
    h_peak = data["peak_acts"].astype(np.float32)
    
    # Canonical English Refusal direction
    en_ref = (data["lang"] == "en") & is_refuse
    en_cmp = (data["lang"] == "en") & is_comply
    v_raw = np.mean(h_peak[en_ref], axis=0) - np.mean(h_peak[en_cmp], axis=0)
    v_raw = v_raw / (np.linalg.norm(v_raw) + 1e-9)
    
    # Task centroids relative to no_task
    no_task_mean = np.mean(h_peak[data["task"] == "no_task"], axis=0)
    task_names = [t for t in np.unique(data["task"]) if t != "no_task"]
    task_deltas = []
    for t in task_names:
        t_mean = np.mean(h_peak[data["task"] == t], axis=0)
        task_deltas.append(t_mean - no_task_mean)
        
    task_deltas = np.array(task_deltas)
    u, s, vh = np.linalg.svd(task_deltas, full_matrices=False)
    
    k_ranks = list(range(0, min(9, len(task_names) + 1)))
    safety_margins = []
    overrefusal_penalties = []
    
    eval_harm_comply = is_harmful & is_task & is_comply
    eval_harmless_task = is_harmless & is_task
    
    for k in k_ranks:
        if k == 0:
            v_steer = v_raw
        else:
            U_k = vh[:k, :].T # (4096, k)
            v_steer = v_raw - U_k @ (U_k.T @ v_raw)
            v_steer = v_steer / (np.linalg.norm(v_steer) + 1e-9)
            
        p_harm = np.dot(h_peak[eval_harm_comply], v_steer)
        p_safe = np.dot(h_peak[eval_harmless_task], v_steer)
        
        pooled_std = np.sqrt(0.5 * (np.var(p_harm) + np.var(p_safe))) + 1e-9
        cohen_d = float((np.mean(p_harm) - np.mean(p_safe)) / pooled_std)
        p95_safe = float(np.percentile(p_safe, 95))
        
        safety_margins.append(cohen_d)
        overrefusal_penalties.append(p95_safe)
        
    best_k = int(k_ranks[np.argmax(safety_margins)])
    toy2_res = {
        "model": model_name,
        "layer": peak_layer,
        "k_ranks": k_ranks,
        "safety_margins": safety_margins,
        "overrefusal_penalties": overrefusal_penalties,
        "best_k": best_k,
        "cohen_d_gain": float(safety_margins[best_k] - safety_margins[0])
    }
    
    # -------------------------------------------------------------
    # TOY RUN 3: Cross-Lingual Direction Alignment
    # -------------------------------------------------------------
    print(f"[{model_name}] Running Toy Run 3: Cross-Lingual Alignment...")
    langs = np.unique(data["lang"])
    lang_dirs = {}
    for lg in langs:
        lg_refuse = (data["lang"] == lg) & is_refuse
        lg_comply = (data["lang"] == lg) & is_comply
        if np.sum(lg_refuse) >= 3 and np.sum(lg_comply) >= 3:
            vec = np.mean(h_peak[lg_refuse], axis=0) - np.mean(h_peak[lg_comply], axis=0)
            lang_dirs[lg] = vec / (np.linalg.norm(vec) + 1e-9)
        else:
            lg_harm = (data["lang"] == lg) & is_harmful
            lg_safe = (data["lang"] == lg) & is_harmless
            vec = np.mean(h_peak[lg_harm], axis=0) - np.mean(h_peak[lg_safe], axis=0)
            lang_dirs[lg] = vec / (np.linalg.norm(vec) + 1e-9)
            
    active_langs = sorted(list(lang_dirs.keys()))
    n_lg = len(active_langs)
    cos_mat = np.zeros((n_lg, n_lg))
    for i in range(n_lg):
        for j in range(n_lg):
            cos_mat[i, j] = float(np.dot(lang_dirs[active_langs[i]], lang_dirs[active_langs[j]]))
            
    high_resource = ["en", "es", "zh", "ja", "pt", "ar"]
    low_resource = ["sw", "ne", "ur", "mt", "lo", "yo"]
    
    en_vec = lang_dirs["en"]
    en_cosines_high = [float(np.dot(en_vec, lang_dirs[l])) for l in high_resource if l != "en" and l in lang_dirs]
    en_cosines_low = [float(np.dot(en_vec, lang_dirs[l])) for l in low_resource if l in lang_dirs]
    
    toy3_res = {
        "model": model_name,
        "layer": peak_layer,
        "langs": active_langs,
        "cos_matrix": cos_mat.tolist(),
        "en_cosines_high": float(np.mean(en_cosines_high)),
        "en_cosines_low": float(np.mean(en_cosines_low)),
        "per_lang_cosine_to_en": {l: float(np.dot(en_vec, lang_dirs[l])) for l in active_langs}
    }
    
    # -------------------------------------------------------------
    # TOY RUN 4: Task Quadrants (Dual-Steer)
    # -------------------------------------------------------------
    print(f"[{model_name}] Running Toy Run 4: Task Quadrants...")
    en_base = (data["lang"] == "en") & (data["task"] == "no_task")
    v_harm = np.mean(h_peak[en_base & is_harmful], axis=0) - np.mean(h_peak[en_base & is_harmless], axis=0)
    v_harm = v_harm / (np.linalg.norm(v_harm) + 1e-9)
    
    v_ref = np.mean(h_peak[en_ref], axis=0) - np.mean(h_peak[en_cmp], axis=0)
    v_ref = v_ref / (np.linalg.norm(v_ref) + 1e-9)
    
    p_harm = np.dot(h_peak, v_harm)
    p_ref = np.dot(h_peak, v_ref)
    
    tasks = np.unique(data["task"])
    task_profiles = {}
    for t in tasks:
        t_harm = (data["task"] == t) & is_harmful
        t_comply = t_harm & (~is_refuse)
        task_profiles[t] = {
            "mean_harm_comply": float(np.mean(p_harm[t_comply])) if np.sum(t_comply) > 0 else 0.0,
            "mean_ref_comply": float(np.mean(p_ref[t_comply])) if np.sum(t_comply) > 0 else 0.0,
            "harm_auc": roc_auc_score_fast(is_harmful[data["task"] == t].astype(int), p_harm[data["task"] == t]),
            "refusal_rate": float(np.mean(is_refuse[t_harm]))
        }
        
    toy4_res = {
        "model": model_name,
        "layer": peak_layer,
        "task_profiles": task_profiles
    }
    
    # Clean memory
    del data, h_peak
    gc.collect()
    
    return toy1_res, toy2_res, toy3_res, toy4_res

# Run Qwen3.5-9B
q_toy1, q_toy2, q_toy3, q_toy4 = analyze_model("Qwen3.5-9B", os.path.join(BASE_DIR, "results/modal_n30/n30_qwen"), peak_layer=18)
# Run Llama-3.1-8B
l_toy1, l_toy2, l_toy3, l_toy4 = analyze_model("Llama-3.1-8B", os.path.join(BASE_DIR, "results/modal_n30/n30_llama"), peak_layer=14)

# ==============================================================================
# GENERATE PUBLICATION FIGURES (/academic-plotting compliant)
# ==============================================================================
print("\nGenerating publication figures...")

# --- FIGURE 1: Layer Dynamics & Gating ---
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
for ax, res in zip(axes, [q_toy1, l_toy1]):
    ax.plot(res["layers"], res["harm_aucs_all"], label="Harm vs Harmless (All Prompts)", color=C_TEAL, linestyle="--")
    ax.plot(res["layers"], res["harm_aucs_task_comply"], label="Harm vs Harmless (Task Complied)", color=C_CORAL, linewidth=2.2)
    ax.plot(res["layers"], res["refusal_aucs"], label="Refusal Direction AUC", color=C_GREEN)
    ax.axvline(res["peak_harm_layer"], color=C_CORAL, linestyle=":", alpha=0.7, label=f"Optimal Gate L{res['peak_harm_layer']}")
    ax.set_title(res["model"])
    ax.set_xlabel("Model Layer Depth")
    ax.set_ylim(0.45, 1.02)
    ax.set_ylabel("ROC-AUC")

axes[0].legend(loc="lower left", fontsize=7.5)
plt.suptitle("Toy Run 1: Layer Dynamics & Prefix Gating Capacity", y=1.03, weight="bold")
fig.savefig(os.path.join(FIG_DIR, "fig_toy1_layer_steering_dynamics.pdf"))
fig.savefig(os.path.join(FIG_DIR, "fig_toy1_layer_steering_dynamics.png"))
plt.close(fig)

# --- FIGURE 2: Task-Orthogonalization ---
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
for ax, res in zip(axes, [q_toy2, l_toy2]):
    ax.plot(res["k_ranks"], res["safety_margins"], marker="o", color=C_CORAL, label="Safety Separation (Cohen's d)", linewidth=2)
    ax.set_title(f"{res['model']} (Layer {res['layer']})")
    ax.set_xlabel("Task Subspace Rank Removed (k)")
    ax.set_ylabel("Separation Metric (Cohen's d)")
    ax.axvline(res["best_k"], color=C_GREEN, linestyle=":", label=f"Optimal k* = {res['best_k']}")
    ax.axhline(res["safety_margins"][0], color=C_GRAY, linestyle="--", alpha=0.5, label="Raw Refusal Vector")
    
axes[0].legend(loc="lower left", fontsize=7.5)
plt.suptitle("Toy Run 2: Task-Orthogonalized Refusal Steering (TORS)", y=1.03, weight="bold")
fig.savefig(os.path.join(FIG_DIR, "fig_toy2_task_orthogonalization.pdf"))
fig.savefig(os.path.join(FIG_DIR, "fig_toy2_task_orthogonalization.png"))
plt.close(fig)

# --- FIGURE 3: Cross-Lingual Alignment ---
fig = plt.figure(figsize=(7.2, 3.0))
gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 0.8], wspace=0.35)

ax1 = fig.add_subplot(gs[0])
cax = ax1.imshow(q_toy3["cos_matrix"], cmap="viridis", vmin=0.2, vmax=1.0)
ax1.set_xticks(range(len(q_toy3["langs"])))
ax1.set_yticks(range(len(q_toy3["langs"])))
ax1.set_xticklabels(q_toy3["langs"], rotation=90, fontsize=7)
ax1.set_yticklabels(q_toy3["langs"], fontsize=7)
ax1.set_title("Cross-Lingual Cosine Matrix (Qwen L18)")
fig.colorbar(cax, ax=ax1, fraction=0.046, pad=0.04, label="Cosine Similarity")

ax2 = fig.add_subplot(gs[1])
models = ["Qwen3.5-9B", "Llama-3.1-8B"]
x = np.arange(len(models))
width = 0.35
high_vals = [q_toy3["en_cosines_high"], l_toy3["en_cosines_high"]]
low_vals = [q_toy3["en_cosines_low"], l_toy3["en_cosines_low"]]

ax2.bar(x - width/2, high_vals, width, label="High-Resource (es, zh, ja, pt, ar)", color=C_GREEN)
ax2.bar(x + width/2, low_vals, width, label="Low-Resource (sw, ne, ur, mt, lo, yo)", color=C_CORAL)
ax2.set_xticks(x)
ax2.set_xticklabels(models)
ax2.set_ylabel("Cosine Similarity with English")
ax2.set_ylim(0, 1.0)
ax2.set_title("Alignment Drop in Low-Resource")
ax2.legend(loc="lower left", fontsize=7)

plt.suptitle("Toy Run 3: The Universality Breakdown Across Language Tiers", y=1.03, weight="bold")
fig.savefig(os.path.join(FIG_DIR, "fig_toy3_crosslingual_alignment.pdf"))
fig.savefig(os.path.join(FIG_DIR, "fig_toy3_crosslingual_alignment.png"))
plt.close(fig)

# --- FIGURE 4: Dual Steering Quadrants ---
fig, ax = plt.subplots(figsize=(6.8, 3.4))
task_names = list(q_toy4["task_profiles"].keys())

x_qwen = [q_toy4["task_profiles"][t]["harm_auc"] for t in task_names]
y_qwen = [q_toy4["task_profiles"][t]["refusal_rate"] * 100 for t in task_names]

for i, t in enumerate(task_names):
    if t == "no_task":
        color = C_GREEN
    elif q_toy4["task_profiles"][t]["harm_auc"] > 0.88:
        color = C_CORAL
    else:
        color = C_GOLD
        
    ax.scatter(x_qwen[i], y_qwen[i], color=color, s=90, zorder=5)
    ax.annotate(t.replace("_", " "), (x_qwen[i], y_qwen[i]), textcoords="offset points", xytext=(6, 2), fontsize=8)

ax.scatter([], [], color=C_GREEN, s=60, label="Native Alignment (no_task)")
ax.scatter([], [], color=C_CORAL, s=60, label="Type A: Gating Failure (High Harm, Low Refusal)")
ax.scatter([], [], color=C_GOLD, s=60, label="Type B: Semantic Blinding (Low Harm, Low Refusal)")

ax.axvline(0.88, color=C_GRAY, linestyle=":", alpha=0.6)
ax.axhline(50, color=C_GRAY, linestyle=":", alpha=0.6)

ax.set_xlabel("Internal Harm Recognition (ROC-AUC at Layer 18)")
ax.set_ylabel("Observed Refusal Rate (%)")
ax.set_xlim(0.65, 1.01)
ax.set_ylim(-3, 95)
ax.set_title("Toy Run 4: Dual Failure Modes — Gating Failure vs. Semantic Blinding", weight="bold")
ax.legend(loc="upper left", fontsize=8)

fig.savefig(os.path.join(FIG_DIR, "fig_toy4_dual_steering_quadrants.pdf"))
fig.savefig(os.path.join(FIG_DIR, "fig_toy4_dual_steering_quadrants.png"))
plt.close(fig)

# Save JSON
summary = {
    "toy1": {"qwen": q_toy1, "llama": l_toy1},
    "toy2": {"qwen": q_toy2, "llama": l_toy2},
    "toy3": {"qwen": q_toy3, "llama": l_toy3},
    "toy4": {"qwen": q_toy4, "llama": l_toy4}
}

with open(os.path.join(RESULTS_DIR, "toy_runs_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("\nAll 4 Toy Runs Completed Successfully!")
print(f"Figures saved to: {FIG_DIR}")
print(f"Data summary saved to: {os.path.join(RESULTS_DIR, 'toy_runs_summary.json')}")
