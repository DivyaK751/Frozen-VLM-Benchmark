"""Report Figure 2: lenient (bars, 95% CI) and strict (diamonds) scores per model, image mode.
    python scripts/make_fig_results.py      # writes results/figures/results_bars.{pdf,png}
Numbers copied from results/sqa_textvqa_analysis.txt and results/pope_analysis.txt (section 2 of each).
Needs matplotlib (analysis only, so it is not in requirements.txt): pip install matplotlib
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

models = ["ZS", "E0", "E2", "E3", "r4", "r64"]
# (lenient, lo, hi, strict)
data = {
    "ScienceQA-IMG (test, 2,017)": [
        (0.511, 0.489, 0.532, 0.504), (0.463, 0.441, 0.485, 0.421), (0.532, 0.510, 0.553, 0.341),
        (0.502, 0.481, 0.522, 0.276), (0.522, 0.500, 0.542, 0.293), (0.466, 0.442, 0.486, 0.212)],
    "TextVQA (val, 5,000)": [
        (0.053, 0.047, 0.059, 0.049), (0.076, 0.069, 0.083, 0.012), (0.181, 0.171, 0.192, 0.068),
        (0.289, 0.278, 0.300, 0.016), (0.268, 0.255, 0.279, 0.046), (0.296, 0.285, 0.308, 0.010)],
    "POPE accuracy (9,000)": [
        (0.498, 0.487, 0.508, 0.498), (0.500, 0.490, 0.510, 0.500), (0.516, 0.507, 0.526, 0.305),
        (0.501, 0.492, 0.512, 0.501), (0.518, 0.508, 0.529, 0.518), (0.574, 0.564, 0.584, 0.574)],
}
chance = {"ScienceQA-IMG (test, 2,017)": 0.35, "TextVQA (val, 5,000)": None, "POPE accuracy (9,000)": 0.5}

BAR, MARK, INK, MUTED, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e4e4e4"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.45), sharey=False)
x = range(len(models))
for ax, (title, rows) in zip(axes, data.items()):
    len_ = [r[0] for r in rows]
    err = [[r[0] - r[1] for r in rows], [r[2] - r[0] for r in rows]]
    ax.bar(x, len_, width=0.62, color=BAR, edgecolor="white", linewidth=1, zorder=2,
           label="lenient (95% CI)")
    ax.errorbar(x, len_, yerr=err, fmt="none", ecolor=INK, elinewidth=0.8, capsize=2, zorder=3)
    ax.scatter(x, [r[3] for r in rows], marker="D", s=22, color=MARK, edgecolor="white",
               linewidth=1, zorder=4, label="strict (main score)")
    if chance[title] is not None:
        ax.axhline(chance[title], color=MUTED, linestyle="--", linewidth=0.8, zorder=1)
        ax.text(-0.45, chance[title] + 0.012, "chance", color=MUTED, ha="left", fontsize=6.5)
    ax.set_title(title, fontsize=8.5, color=INK)
    ax.set_xticks(list(x)); ax.set_xticklabels(models, fontsize=7.5)
    ax.set_ylim(0, 0.65 if "TextVQA" not in title else 0.35)
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(MUTED); ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
axes[0].set_ylabel("Accuracy", color=INK)
h, l = axes[0].get_legend_handles_labels(); h, l = h[::-1], l[::-1]
fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04), fontsize=7.5)
fig.tight_layout(rect=(0, 0, 1, 0.93))
OUT = Path(__file__).resolve().parents[1] / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "results_bars.pdf")
fig.savefig(OUT / "results_bars.png", dpi=200)
