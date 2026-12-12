"""Slide figure: 169 vs 729 visual tokens for E2 and E3 (seed 0, image mode).

    python scripts/plot_tokens.py            # reads results/eval_metrics/*.json, writes results/figures/tokens_169_vs_729.{png,svg}

One panel per benchmark (accuracy, shared 0-70% axis). Under each value: the share of answers that could not be parsed
(format failures), which are scored wrong. POPE panel has the 50% chance line.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
METRICS = REPO / "results" / "eval_metrics"
OUT = REPO / "results" / "figures"

SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"     # same tokens as plot_loss.py
TOKENS = [("169 tokens (pooled 13×13)", "", "#86b6ef"), ("729 tokens (all patches)", "_729", "#104281")]
MODELS = [("E2\nprojector only", "e2"), ("E3\nprojector + LoRA", "e3")]
BENCHES = [("ScienceQA", "scienceqa"), ("TextVQA", "textvqa"), ("POPE", "pope")]


def head(m, bench):
    return m[bench]["all"] if bench == "pope" else m[bench]


def main():
    runs = {f"{key}{suffix}": json.load(open(METRICS / f"{key}{suffix}_seed0.json"))
            for _, key in MODELS for _, suffix, _ in TOKENS}
    plot(runs, "tokens_169_vs_729", slide=False)
    plot(runs, "tokens_169_vs_729_slide", slide=True)     # no title or footnote: the slide carries them


def plot(runs, name, slide):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.75) if slide else (12, 4.6), facecolor=SURFACE, sharey=True)
    width, gap = 0.42, 0.03
    for ax, (title, bench) in zip(axes, BENCHES):
        ax.set_facecolor(SURFACE)
        for i, (_, key) in enumerate(MODELS):
            for j, (label, suffix, color) in enumerate(TOKENS):
                h = head(runs[f"{key}{suffix}"], bench)
                acc, ff = 100 * h["accuracy"], 100 * h["format_failure_rate"]
                x = i + (j - 0.5) * (width + gap)
                ax.bar(x, acc, width, color=color, label=label if (i == 0 and bench == "scienceqa") else None, zorder=3)
                ax.text(x, acc + 1.2, f"{acc:.1f}%", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=INK)
                ax.text(x, acc + 5.4, f"fail {ff:.0f}%", ha="center", va="bottom", fontsize=7.5, color=INK_2)
        if bench == "pope":
            ax.axhline(50, color=INK_2, linestyle=(0, (4, 3)), linewidth=1.2, zorder=2)
            ax.text(-0.52, 50.8, "chance (50%)", ha="left", va="bottom", fontsize=8.5, color=INK_2)
        ax.set_title(title, loc="left", color=INK, fontsize=12.5, fontweight="bold", pad=8)
        ax.set_xticks(range(len(MODELS)), [m for m, _ in MODELS])
        ax.set_xlim(-0.55, 1.55)
        ax.set_ylim(0, 72)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.tick_params(colors=INK_2, labelsize=9.5, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    axes[0].set_ylabel("Accuracy (%)", color=INK_2, fontsize=10)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}"))

    fig.legend(frameon=False, fontsize=9.5, labelcolor=INK_2, ncol=2, loc="upper right", bbox_to_anchor=(0.995, 0.995))
    if slide:
        fig.tight_layout(rect=(0, 0, 1, 0.94))
    else:
        fig.suptitle("More visual tokens: 729 vs 169", x=0.01, ha="left", y=0.985, fontsize=14, fontweight="bold", color=INK)
        fig.text(0.01, 0.015, "Seed 0, image mode, full test sets. fail = share of answers that could not be parsed (scored wrong). "
                 "E3's POPE score comes from answering \"yes\" to 95–100% of questions.", fontsize=8.5, color=INK_2)
        fig.tight_layout(rect=(0, 0.04, 1, 0.955))
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, facecolor=SURFACE)
    print("wrote", OUT / f"{name}.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
