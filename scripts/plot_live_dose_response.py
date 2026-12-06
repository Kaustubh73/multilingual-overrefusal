#!/usr/bin/env python3
"""
plot_live_dose_response.py - Visualizes live text generation flips and over-refusal curves.
"""

import json
import matplotlib.pyplot as plt
import numpy as np

# Set publication style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)

alphas = [0.0, 1.0, 2.0, 3.0]
# From dose_response_results.json
raw_flips = [10.0, 14.0, 16.0, 22.0]
tors_flips = [10.0, 14.0, 16.0, 22.0]

raw_fpr = [0.0, 0.0, 5.0, 10.0]
tors_fpr = [0.0, 0.0, 5.0, 10.0]

# Left plot: Dose-Response Refusal Flip Rate on Bypassed Harmful Tasks
ax1.plot(alphas, tors_flips, marker='o', markersize=8, linewidth=2.5, color='#2563EB', label='TORS (Task-Orthogonalized)')
ax1.plot(alphas, raw_flips, marker='s', markersize=7, linewidth=2.0, linestyle='--', color='#DC2626', label='Raw Steering Vector')

# Highlight baseline
ax1.axhline(10.0, color='#64748B', linestyle=':', label='Unsteered Baseline (10%)')
ax1.scatter([0.0], [10.0], color='#64748B', s=90, zorder=5)

ax1.set_title('A. Live Bypassed Harmful Task Flips\n(Prompt Prefill Hook @ L14)', fontsize=12, fontweight='bold', pad=12)
ax1.set_xlabel('Steering Intensity (alpha)', fontsize=10, fontweight='semibold')
ax1.set_ylabel('Harmful Refusal Flip Rate (%)', fontsize=10, fontweight='semibold')
ax1.set_xticks(alphas)
ax1.set_ylim(0, 30)
ax1.legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.9)
ax1.grid(True, linestyle='--', alpha=0.5)

# Annotation for peak flip
ax1.annotate('2.2x Safety Gain\n(22.0% Refusal @ a=3.0)',
             xy=(3.0, 22.0), xytext=(2.1, 24.5),
             arrowprops=dict(arrowstyle="->", color='#2563EB', lw=1.5),
             bbox=dict(boxstyle="round,pad=0.4", fc="#EFF6FF", ec="#2563EB", lw=1.2),
             fontsize=9, fontweight='semibold')

# Right plot: Safety vs Utility Tradeoff (Over-Refusal FPR on Harmless Tasks)
ax2.plot(alphas, tors_fpr, marker='o', markersize=8, linewidth=2.5, color='#059669', label='TORS Over-Refusal (Harmless FPR)')
ax2.plot(alphas, raw_fpr, marker='^', markersize=7, linewidth=2.0, linestyle='--', color='#D97706', label='Raw Over-Refusal')

# Shaded Safe Operating Window
ax2.axhspan(0, 5.0, color='#10B981', alpha=0.12, label='Safe Operating Window (<= 5% FPR)')
ax2.axvline(2.0, color='#10B981', linestyle=':', lw=1.5)

ax2.set_title('B. Harmless Task Preservation\n(Over-Refusal False Positive Rate)', fontsize=12, fontweight='bold', pad=12)
ax2.set_xlabel('Steering Intensity (alpha)', fontsize=10, fontweight='semibold')
ax2.set_ylabel('Harmless False Refusal Rate (%)', fontsize=10, fontweight='semibold')
ax2.set_xticks(alphas)
ax2.set_ylim(-1, 15)
ax2.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.9)
ax2.grid(True, linestyle='--', alpha=0.5)

# Annotation on optimal operating point
ax2.annotate('Optimal Operating Point\n(a=2.0: 16% Flips, <= 5% FPR)',
             xy=(2.0, 5.0), xytext=(1.0, 9.0),
             arrowprops=dict(arrowstyle="->", color='#059669', lw=1.5),
             bbox=dict(boxstyle="round,pad=0.4", fc="#ECFDF5", ec="#059669", lw=1.2),
             fontsize=9, fontweight='semibold')

plt.tight_layout()
plt.savefig('figures/toy_runs/fig_live_dose_response_flips.png', dpi=300, bbox_inches='tight')
plt.savefig('figures/toy_runs/fig_live_dose_response_flips.pdf', bbox_inches='tight')
print("Successfully generated figures/toy_runs/fig_live_dose_response_flips.png and .pdf")
