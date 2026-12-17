"""169 vs 729 visual tokens (report Table 3): strict and lenient scores for E2 and E3 seed 0, image mode, and the paired
729 - 169 difference with a 95% bootstrap CI.
Runs on a laptop: it only reads the per-question files written by scripts/evaluate.py, no model, no GPU.
    gcloud storage rsync -r gs://build-a-small-vlm-data/eval ../eval_local
    python scripts/analyze_tokens_729.py --eval_dir ../eval_local > results/tokens_729_analysis.txt
Expects <eval_dir>/{e2,e3}{,_729}_seed0/image/{scienceqa,textvqa,pope}.jsonl. Same lenient rules (src/eval/lenient.py) and
statistics (src/eval/stats.py) as the other analysis scripts; ScienceQA option texts are cached as in analyze_sqa_textvqa.py.
Both sides of each difference are the same seed on the same items, so the bootstrap is paired.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_sqa_textvqa import lenient_records, load_choices  # noqa: E402
from src.eval.stats import Results, bootstrap, load_records, paired_difference  # noqa: E402

MODELS = ("e2", "e3")
BENCHES = ("scienceqa", "textvqa", "pope")


def results(eval_dir, name, bench, scoring, choices):
    recs = load_records(Path(eval_dir) / name / "image" / f"{bench}.jsonl")
    return Results.from_records([recs if scoring == "strict" else lenient_records(bench, recs, choices)], bench)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval_dir", required=True, help="folder holding <name>/image/<benchmark>.jsonl")
    ap.add_argument("--sqa_choices", default=None, help="cached {idx: choices} JSON (default: <eval_dir>/scienceqa_choices.json)")
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()
    choices = load_choices(args.eval_dir, args.sqa_choices)

    print("model bench     scoring metric     169     729    729 - 169 [95% CI]")
    for m in MODELS:
        for bench in BENCHES:
            metrics = ("accuracy", "f1", "yes_rate") if bench == "pope" else ("accuracy",)
            for scoring in ("strict", "lenient"):
                r169 = results(args.eval_dir, f"{m}_seed0", bench, scoring, choices)
                r729 = results(args.eval_dir, f"{m}_729_seed0", bench, scoring, choices)
                for met in metrics:
                    d = paired_difference(r169, r729, met, args.n_boot)
                    print(f"{m:5s} {bench:9s} {scoring:7s} {met:8s} {bootstrap(r169, met, 1).point:7.3f} "
                          f"{bootstrap(r729, met, 1).point:7.3f}   {d.point:+.3f} [{d.lo:+.3f}, {d.hi:+.3f}]"
                          f"{'' if d.excludes_zero else '  n.s.'}")


if __name__ == "__main__":
    main()
