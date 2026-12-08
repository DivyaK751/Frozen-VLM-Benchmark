"""Training-loss curves for the report: Stage 2 runs on one shared step axis.

Figure 1 (loss_e2_e3_e0.png): E2 (projector only) vs E3 (projector + LoRA), both seeds, plus E0 (text-only LoRA).
Figure 2 (loss_rank.png):     LoRA rank 4 / 16 / 64 (rank 16 = E3, mean of the two seeds).

Reads each run's train_log.jsonl (one JSON line every 10 steps). Copy the logs first, e.g.

    for r in e2_seed0_lr1e-4 e2_seed1 e3_seed0 e3_seed1 e0 a1_rank4 a2_rank64; do
      gcloud storage cp gs://build-a-small-vlm-data/runs/$r/train_log.jsonl ../runs_local/$r/train_log.jsonl
    done
    python scripts/plot_loss.py --runs_dir ../runs_local --out_dir results/figures

Needs matplotlib (analysis only, so it is not in requirements.txt): pip install matplotlib

Spot restarts resume from the last checkpoint, so a log can contain the same step twice (logged before the
restart and again after it). The value written last is the one the final model actually trained through, so
it is kept. Curves are a trailing mean over `--smooth` logged points (default 5 = 50 steps); the y-values are
training loss, which counts as held-out here because training is 1 epoch.
"""

import argparse
import json
from pathlib import Path

RUNS = {  # label -> run folder name under runs_dir
    "E2 seed 0": "e2_seed0_lr1e-4",
    "E2 seed 1": "e2_seed1",
    "E3 seed 0": "e3_seed0",
    "E3 seed 1": "e3_seed1",
    "E0": "e0",
    "Rank 4": "a1_rank4",
    "Rank 64": "a2_rank64",
}

# Reference categorical palette (light mode), validated for colour-blind separation; ordinal blue ramp for rank.
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
RANK_RAMP = {"Rank 4": "#86b6ef", "Rank 16": "#2a78d6", "Rank 64": "#104281"}


def load_log(path):
    """Return sorted (steps, losses), keeping the last value logged for each step."""
    by_step = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if "step" in rec and "loss" in rec:
            by_step[int(rec["step"])] = float(rec["loss"])
    steps = sorted(by_step)
    return steps, [by_step[s] for s in steps]


def smooth(values, k):
    out, total = [], 0.0
    for i, v in enumerate(values):
        total += v
        if i >= k:
            total -= values[i - k]
        out.append(total / min(i + 1, k))
    return out


def mean_curves(curves):
    """Average several (steps, losses) curves on the steps they share."""
    common = sorted(set.intersection(*(set(s) for s, _ in curves)))
    maps = [dict(zip(s, l)) for s, l in curves]
    return common, [sum(m[s] for m in maps) / len(maps) for s in common]


def style_axes(ax, title):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Training step (1 epoch = 1,232 steps)", color=INK_2, fontsize=9.5)
    ax.set_ylabel("Training loss", color=INK_2, fontsize=9.5)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def spread_labels(ends, min_gap):
    """Nudge end-label y positions apart so they never overlap. ends: list of (y, key). Returns {key: y}."""
    ends = sorted(ends)
    placed = []
    for y, key in ends:
        if placed and y - placed[-1][0] < min_gap:
            y = placed[-1][0] + min_gap
        placed.append((y, key))
    return {k: y for y, k in placed}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs_dir", required=True, help="folder holding <run>/train_log.jsonl")
    ap.add_argument("--out_dir", default="results/figures")
    ap.add_argument("--smooth", type=int, default=5, help="trailing mean over this many logged points")
    ap.add_argument("--start_step", type=int, default=20, help="skip the first steps (warm-up spike)")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    logs = {}
    for label, folder in RUNS.items():
        path = Path(args.runs_dir) / folder / "train_log.jsonl"
        if not path.exists():
            raise SystemExit(f"missing {path}")
        s, l = load_log(path)
        # regular log points only (every 10 steps); the extra line at the final step (1232) would add a hook
        keep = [i for i, x in enumerate(s) if x >= args.start_step and x % 10 == 0]
        logs[label] = ([s[i] for i in keep], [l[i] for i in keep])

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def finish(fig, ax, name, note):
        ax.margins(x=0.02)
        ax.set_xlim(right=ax.get_xlim()[1] * 1.13)      # room for the direct labels
        ax.set_xticks(range(0, 1201, 200))
        fig.text(0.01, 0.01, note, fontsize=8, color=INK_2)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        for ext in ("png", "svg"):
            fig.savefig(out / f"{name}.{ext}", dpi=200, facecolor=SURFACE)
        plt.close(fig)
        print(f"wrote {out / name}.png/.svg")

    note = f"Lines: trailing mean of {args.smooth} logged points ({args.smooth * 10} steps). Solid = seed 0, dashed = seed 1."

    # Figure 1: E2 vs E3 vs E0
    fig, ax = plt.subplots(figsize=(7.5, 4.4), facecolor=SURFACE)
    style_axes(ax, "Stage 2 training loss: LoRA lowers loss well below projector-only")
    series = [("E2 seed 0", BLUE, "-"), ("E2 seed 1", BLUE, "--"),
              ("E3 seed 0", ORANGE, "-"), ("E3 seed 1", ORANGE, "--"), ("E0", AQUA, "-")]
    ends = []
    for label, color, ls in series:
        s, l = logs[label]
        y = smooth(l, args.smooth)
        ax.plot(s, y, color=color, linestyle=ls, linewidth=2, label=label, solid_capstyle="round")
        if label in ("E2 seed 0", "E3 seed 0", "E0"):
            ends.append((y[-1], label))
    names = {"E2 seed 0": "E2: projector only", "E3 seed 0": "E3: projector + LoRA", "E0": "E0: text-only LoRA"}
    ymin, ymax = ax.get_ylim()
    pos = spread_labels(ends, (ymax - ymin) * 0.06)
    for label in pos:
        s, _ = logs[label]
        ax.annotate(names[label], (s[-1], pos[label]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK_2, ncol=5, loc="upper right",
              bbox_to_anchor=(1.0, 1.0), handlelength=2.2)
    finish(fig, ax, "loss_e2_e3_e0", note)

    # Figure 2: LoRA rank
    fig, ax = plt.subplots(figsize=(7.5, 4.4), facecolor=SURFACE)
    style_axes(ax, "LoRA rank: more capacity, lower training loss")
    rank_curves = {"Rank 4": logs["Rank 4"], "Rank 16": mean_curves([logs["E3 seed 0"], logs["E3 seed 1"]]),
                   "Rank 64": logs["Rank 64"]}
    ends = []
    for label, (s, l) in rank_curves.items():
        y = smooth(l, args.smooth)
        ax.plot(s, y, color=RANK_RAMP[label], linewidth=2, label=label, solid_capstyle="round")
        ends.append((y[-1], label))
    ymin, ymax = ax.get_ylim()
    pos = spread_labels(ends, (ymax - ymin) * 0.06)
    text = {"Rank 4": "Rank 4 (α 8)", "Rank 16": "Rank 16 = E3 (α 32)", "Rank 64": "Rank 64 (α 128)"}
    for label, y in pos.items():
        s, _ = rank_curves[label]
        ax.annotate(text[label], (s[-1], y), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK_2, ncol=3, loc="upper right")
    finish(fig, ax, "loss_rank",
           f"Lines: trailing mean of {args.smooth} logged points ({args.smooth * 10} steps). "
           "Rank 16 is the mean of E3's two seeds; ranks 4 and 64 have one seed each.")


if __name__ == "__main__":
    main()
