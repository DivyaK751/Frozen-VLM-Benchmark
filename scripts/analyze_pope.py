"""POPE analysis for H2 (E2 vs E3 hallucination) and the POPE part of H3 (blank-image drop).

Runs on a laptop: it only reads the per-question files written by scripts/evaluate.py, no model, no GPU.

    python scripts/analyze_pope.py --eval_dir ../eval_local
    python scripts/analyze_pope.py --eval_dir ../eval_local --n_boot 200      # faster, rougher CIs

Expects <eval_dir>/<name>/<mode>/pope.jsonl. Prints all tables and writes them to <eval_dir>/pope_analysis.json.

Two scorings are reported side by side:
  strict   the main score (abstract.md section 7): the answer must begin with yes/no; anything else is a
           format failure and counts as wrong.
  lenient  the rule of LLaVA's own POPE script: keep the first sentence, drop commas; if it contains the
           word "no", "No" or "not" the answer is "no", otherwise "yes". So "There is a cup in the image."
           counts as "yes". Secondary score, used to separate answer format from the yes/no decision.

All numbers are means over seeds where a model has two (E2, E3), with 95% bootstrap CIs over the 9,000
test items; comparisons are paired (the same resampled items for both sides). See src/eval/stats.py.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.metrics import pope_breakdown  # noqa: E402
from src.eval.stats import Results, bootstrap, load_records, paired_difference, relative_drop  # noqa: E402

SPLITS = (None, "random", "popular", "adversarial")
MODELS = {  # label: list of run names (seeds)
    "E2": ["e2_seed0", "e2_seed1"],
    "E3": ["e3_seed0", "e3_seed1"],
    "E0": ["e0"],
    "zero-shot": ["zeroshot_text_only"],
    "rank 4": ["a1_rank4"],
    "rank 64": ["a2_rank64"],
}


def lenient_answer(output):
    """'yes' or 'no' by the LLaVA eval_pope.py rule."""
    words = output.split(".")[0].replace(",", "").split()
    return "no" if ("No" in words or "no" in words or "not" in words) else "yes"


def lenient_records(records):
    out = []
    for r in records:
        pred = lenient_answer(r["output"])
        out.append({**r, "pred": pred, "score": float(pred == r["gold"]), "format_failure": False,
                    "pred_yes": pred == "yes", "said_yes": pred == "yes"})
    return out


def load_all(eval_dir):
    runs = {}
    for path in sorted(Path(eval_dir).glob("*/*/pope.jsonl")):
        name, mode = path.parent.parent.name, path.parent.name
        recs = load_records(path)
        runs[(name, mode)] = {"strict": recs, "lenient": lenient_records(recs)}
    return runs


def get(runs, label, mode, scoring, split=None):
    """Results for a model (all its seeds) in one mode, or None if any seed is missing."""
    names = MODELS[label]
    if any((n, mode) not in runs for n in names):
        return None
    return Results.from_records([runs[(n, mode)][scoring] for n in names], "pope", split=split)


def no_answers(records):
    """How often the model answered "no", and how often that "no" was right."""
    nos = [r for r in records if r["pred"] == "no"]
    return len(nos), sum(r["gold"] == "no" for r in nos)


def fmt(ci):
    return f"{ci.point:.3f} [{ci.lo:.3f}, {ci.hi:.3f}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval_dir", required=True, help="folder holding <name>/<mode>/pope.jsonl")
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()

    runs = load_all(args.eval_dir)
    if not runs:
        raise SystemExit(f"no */*/pope.jsonl found under {args.eval_dir}")
    n_items = {len(v["strict"]) for v in runs.values()}
    print(f"loaded {len(runs)} runs; questions per run: {sorted(n_items)}")
    if len(n_items) != 1:
        print("WARNING: runs have different numbers of questions; paired comparisons will fail")
    report = {}

    # 1. every run, both scorings -------------------------------------------------------------
    print("\n== 1. Every run (one seed each): strict vs lenient ==")
    print(f"{'run':<20}{'mode':<10}{'strict acc':>11}{'strict F1':>10}{'fmt fail':>9}"
          f"{'len acc':>9}{'len F1':>8}{'len yes':>9}{'# no':>7}{'no correct':>11}")
    t1 = []
    for (name, mode), v in runs.items():
        s = Results.from_records([v["strict"]], "pope")
        l = Results.from_records([v["lenient"]], "pope")
        ff = sum(r["format_failure"] for r in v["strict"]) / len(v["strict"])
        n_no, n_no_ok = no_answers(v["lenient"])
        row = {"run": name, "mode": mode,
               "strict_acc": bootstrap(s, "accuracy", 1).point, "strict_f1": bootstrap(s, "f1", 1).point,
               "format_failure_rate": ff,
               "lenient_acc": bootstrap(l, "accuracy", 1).point, "lenient_f1": bootstrap(l, "f1", 1).point,
               "lenient_yes_rate": bootstrap(l, "yes_rate", 1).point,
               "n_no": n_no, "n_no_correct": n_no_ok}
        t1.append(row)
        ok = f"{n_no_ok / n_no:.0%}" if n_no else "-"
        print(f"{name:<20}{mode:<10}{row['strict_acc']:>11.3f}{row['strict_f1']:>10.3f}{ff:>9.1%}"
              f"{row['lenient_acc']:>9.3f}{row['lenient_f1']:>8.3f}{row['lenient_yes_rate']:>9.1%}"
              f"{n_no:>7}{ok:>11}")
    print("  (always answering yes gives accuracy 0.500, F1 0.667; '# no' and 'no correct' use the lenient answer)")
    report["runs"] = t1

    # 2. models with CIs, image mode, per split, lenient and strict ----------------------------
    print("\n== 2. Models, image mode (text-only models: no_image), mean over seeds, 95% CI ==")
    t2 = {}
    for scoring in ("strict", "lenient"):
        print(f"-- {scoring} --")
        print(f"{'model':<11}{'split':<13}{'accuracy':>24}{'F1':>24}{'yes rate':>24}")
        for label in MODELS:
            mode = "no_image" if label in ("E0", "zero-shot") else "image"
            for split in SPLITS:
                res = get(runs, label, mode, scoring, split)
                if res is None:
                    continue
                cis = {m: bootstrap(res, m, args.n_boot) for m in ("accuracy", "f1", "yes_rate")}
                t2[f"{scoring}|{label}|{split or 'all'}"] = {m: vars(c) for m, c in cis.items()}
                print(f"{label:<11}{split or 'all':<13}" + "".join(f"{fmt(cis[m]):>24}" for m in cis))
    report["models"] = t2

    # 3. H2: E3 - E2, image mode, paired -------------------------------------------------------
    print("\n== 3. H2: E3 minus E2, image mode (paired, mean over 2 seeds each) ==")
    print("   H2 predicts E2 hallucinates more: E3 - E2 > 0 for F1, < 0 for yes rate, gap largest on adversarial")
    t3 = {}
    for scoring in ("strict", "lenient"):
        for split in SPLITS:
            a, b = get(runs, "E2", "image", scoring, split), get(runs, "E3", "image", scoring, split)
            if a is None or b is None:
                continue
            for m in ("f1", "accuracy", "yes_rate"):
                ci = paired_difference(a, b, m, args.n_boot)
                t3[f"{scoring}|{split or 'all'}|{m}"] = {**vars(ci), "excludes_zero": ci.excludes_zero}
                print(f"{scoring:<8}{split or 'all':<13}{m:<10}{fmt(ci):>26}"
                      f"{'   significant' if ci.excludes_zero else '   n.s.'}")
    report["h2_e3_minus_e2"] = t3

    # 4. H3 (POPE part): blank-image drop -------------------------------------------------------
    print("\n== 4. H3, POPE: relative drop (S_img - S_gray) / (S_img - 0.5), accuracy ==")
    print("   undefined when S_img is not above chance; 'left out' = resamples where it was undefined")
    t4 = {}
    for scoring in ("strict", "lenient"):
        for label in ("E2", "E3", "rank 4", "rank 64"):
            img, gray = get(runs, label, "image", scoring), get(runs, label, "gray", scoring)
            if img is None or gray is None:
                continue
            ci, left_out = relative_drop(img, gray, args.n_boot)
            diff = paired_difference(gray, img, "accuracy", args.n_boot)   # S_img - S_gray
            t4[f"{scoring}|{label}"] = {"relative_drop": vars(ci), "left_out": left_out,
                                        "s_img_minus_s_gray": vars(diff)}
            print(f"{scoring:<8}{label:<9} S_img - S_gray = {fmt(diff)}   relative drop = "
                  f"{ci.point:.3f} [{ci.lo:.3f}, {ci.hi:.3f}]   left out {left_out}/{args.n_boot}")
    report["h3_pope"] = t4

    # 5. H3 last part: image models vs E0 -------------------------------------------------------
    print("\n== 5. Image models (image mode) minus E0 (no_image), lenient accuracy, paired ==")
    e0 = get(runs, "E0", "no_image", "lenient")
    t5 = {}
    if e0 is not None:
        for label in ("E2", "E3", "rank 4", "rank 64"):
            res = get(runs, label, "image", "lenient")
            if res is None:
                continue
            ci = paired_difference(e0, res, "accuracy", args.n_boot)
            t5[label] = {**vars(ci), "excludes_zero": ci.excludes_zero}
            print(f"{label:<9}{fmt(ci):>26}{'   significant' if ci.excludes_zero else '   n.s.'}")
    report["vs_e0"] = t5

    # 6. which objects get hallucinated (lenient, image mode, seed 0) --------------------------
    print("\n== 6. Hallucination rate by object category (said yes when the object is absent), "
          "lenient, image mode ==")
    t6 = {}
    for name in ("e2_seed0", "e3_seed0", "a2_rank64"):
        if (name, "image") not in runs:
            continue
        bd = pope_breakdown(runs[(name, "image")]["lenient"], by="supercategory")
        t6[name] = bd
        print(f"-- {name} --  " + ", ".join(
            f"{k} {v['hallucination_rate']:.0%} (n={v['n_absent']})" for k, v in bd.items()
            if v["hallucination_rate"] is not None))
    report["hallucination_by_supercategory"] = t6

    out = Path(args.eval_dir) / "pope_analysis.json"
    json.dump(report, open(out, "w"), indent=2, default=float)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
