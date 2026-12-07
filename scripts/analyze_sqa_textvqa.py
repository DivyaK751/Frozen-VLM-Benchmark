"""ScienceQA and TextVQA analysis for H1 (E2 vs E3), H3 (blank-image drop) and the rank ablation.
The companion of scripts/analyze_pope.py: same models, same statistics (src/eval/stats.py), same lenient
rules (src/eval/lenient.py), and it reads POPE too for the cross-benchmark parts of H1 and H3.

Runs on a laptop: it only reads the per-question files written by scripts/evaluate.py, no model, no GPU.

    gcloud storage rsync -r gs://build-a-small-vlm-data/eval ../eval_local
    python scripts/analyze_sqa_textvqa.py --eval_dir ../eval_local > ../sqa_textvqa_analysis.txt
    python scripts/analyze_sqa_textvqa.py --eval_dir ../eval_local --n_boot 200     # faster, rougher CIs

Expects <eval_dir>/<name>/<mode>/{scienceqa,textvqa,pope}.jsonl. Writes <eval_dir>/sqa_textvqa_analysis.json.

Lenient ScienceQA needs each question's choices, which the JSONL does not hold. The first run downloads
lmms-lab/ScienceQA (ScienceQA-IMG, test) once and caches the choices in <eval_dir>/scienceqa_choices.json;
--sqa_choices points at a cached file instead. Without either, lenient ScienceQA equals strict and says so.

Two scorings, side by side:
  strict   the main score (abstract.md section 7), as written in each record by scripts/evaluate.py.
  lenient  src/eval/lenient.py: ScienceQA also accepts the option text, TextVQA also accepts a human answer
           that appears inside the output, POPE uses LLaVA's eval_pope.py rule. Secondary score.

All numbers are means over seeds where a model has two (E2, E3), with 95% bootstrap CIs over the test items;
comparisons between models are paired (the same resampled items on both sides).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval import lenient  # noqa: E402
from src.eval.stats import (Results, bootstrap, difference_of_gains, difference_samples, load_records,  # noqa: E402
                            paired_difference, relative_drop, _ci)

BENCHES = ("scienceqa", "textvqa")
MODELS = {  # label: list of run names (seeds), as in analyze_pope.py
    "E2": ["e2_seed0", "e2_seed1"],
    "E3": ["e3_seed0", "e3_seed1"],
    "E0": ["e0"],
    "zero-shot": ["zeroshot_text_only"],
    "rank 4": ["a1_rank4"],
    "rank 64": ["a2_rank64"],
}
IMAGE_MODELS = ("E2", "E3", "rank 4", "rank 64")
TEXT_ONLY = ("E0", "zero-shot")


def load_choices(eval_dir, path=None):
    """{idx: [choice texts]} for ScienceQA-IMG test, from a cache file or the Hub (cached afterwards)."""
    cache = Path(path) if path else Path(eval_dir) / "scienceqa_choices.json"
    if cache.exists():
        return {int(k): v for k, v in json.load(open(cache)).items()}
    try:
        from datasets import load_dataset
    except ImportError:
        return None
    print("downloading lmms-lab/ScienceQA (ScienceQA-IMG, test) once for the option texts ...", flush=True)
    ds = load_dataset("lmms-lab/ScienceQA", "ScienceQA-IMG", split="test")
    choices = {i: list(c) for i, c in enumerate(ds["choices"])}
    json.dump(choices, open(cache, "w"))
    return choices


def lenient_records(bench, records, choices):
    if bench == "pope":
        return [lenient.pope_record(r) for r in records]
    if bench == "textvqa":
        return [lenient.textvqa_record(r) for r in records]
    if choices is None:
        return records
    return [lenient.sqa_record(r, choices[r["idx"]]) for r in records]


def load_all(eval_dir, choices):
    runs = {}
    for bench in BENCHES + ("pope",):
        for path in sorted(Path(eval_dir).glob(f"*/*/{bench}.jsonl")):
            name, mode = path.parent.parent.name, path.parent.name
            if not any(name in seeds for seeds in MODELS.values()):
                continue
            recs = load_records(path)
            runs[(bench, name, mode)] = {"strict": recs, "lenient": lenient_records(bench, recs, choices)}
    return runs


def get(runs, bench, label, mode, scoring):
    names = MODELS[label]
    if any((bench, n, mode) not in runs for n in names):
        return None
    return Results.from_records([runs[(bench, n, mode)][scoring] for n in names], bench)


def main_mode(label):
    return "no_image" if label in TEXT_ONLY else "image"


def fmt(ci):
    return f"{ci.point:.3f} [{ci.lo:.3f}, {ci.hi:.3f}]"


def sig(ci):
    return "   significant" if ci.excludes_zero else "   n.s."


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval_dir", required=True, help="folder holding <name>/<mode>/<benchmark>.jsonl")
    ap.add_argument("--sqa_choices", default=None, help="cached {idx: choices} JSON (default: <eval_dir>/scienceqa_choices.json)")
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()

    choices = load_choices(args.eval_dir, args.sqa_choices)
    if choices is None:
        print("NOTE: no ScienceQA choices (install `datasets` or pass --sqa_choices); lenient ScienceQA = strict")
    runs = load_all(args.eval_dir, choices)
    if not any(k[0] in BENCHES for k in runs):
        raise SystemExit(f"no */*/scienceqa.jsonl or textvqa.jsonl found under {args.eval_dir}")
    for bench in BENCHES + ("pope",):
        sizes = sorted({len(v["strict"]) for k, v in runs.items() if k[0] == bench})
        print(f"{bench}: {sum(k[0] == bench for k in runs)} runs, questions per run {sizes}")
    report = {}

    # 0. sanity: E2 in no_image mode must equal zero-shot Qwen (projector unused, LLM frozen) ------------------
    print("\n== 0. Sanity check: E2 no_image vs zero-shot (must be identical) ==")
    for bench in BENCHES:
        zs = runs.get((bench, "zeroshot_text_only", "no_image"))
        for n in MODELS["E2"]:
            e2 = runs.get((bench, n, "no_image"))
            if zs and e2:
                same = [a["output"] for a in zs["strict"]] == [b["output"] for b in e2["strict"]]
                print(f"{bench:<10}{n:<10}{'identical outputs' if same else 'DIFFERENT outputs: check the run'}")

    # 1. every run, both scorings --------------------------------------------------------------------------------
    print("\n== 1. Every run (one seed each): strict vs lenient ==")
    print(f"{'bench':<10}{'run':<20}{'mode':<10}{'strict':>8}{'fmt fail':>10}{'on valid':>10}{'lenient':>9}{'len fail':>10}")
    t1 = []
    for (bench, name, mode), v in sorted(runs.items()):
        if bench not in BENCHES:
            continue
        s, l = v["strict"], v["lenient"]
        valid = [r for r in s if not r["format_failure"]]
        row = {"benchmark": bench, "run": name, "mode": mode,
               "strict": float(np.mean([r["score"] for r in s])),
               "format_failure_rate": 1 - len(valid) / len(s),
               "accuracy_on_valid": float(np.mean([r["score"] for r in valid])) if valid else float("nan"),
               "lenient": float(np.mean([r["score"] for r in l])),
               "lenient_failure_rate": float(np.mean([r["format_failure"] for r in l]))}
        t1.append(row)
        print(f"{bench:<10}{name:<20}{mode:<10}{row['strict']:>8.3f}{row['format_failure_rate']:>10.1%}"
              f"{row['accuracy_on_valid']:>10.3f}{row['lenient']:>9.3f}{row['lenient_failure_rate']:>10.1%}")
    print("  (ScienceQA chance is the mean of 1/number of options; TextVQA chance is 0. TextVQA 'fmt fail' = empty or >10 words,"
          " and counts as scored, not as wrong)")
    report["runs"] = t1

    # 2. models with CIs ------------------------------------------------------------------------------------------
    print("\n== 2. Models, image mode (text-only models: no_image), mean over seeds, 95% CI ==")
    t2 = {}
    print(f"{'model':<11}{'bench':<11}{'strict':>24}{'lenient':>24}")
    for label in MODELS:
        for bench in BENCHES:
            cis = {}
            for scoring in ("strict", "lenient"):
                res = get(runs, bench, label, main_mode(label), scoring)
                if res is not None:
                    cis[scoring] = bootstrap(res, "accuracy", args.n_boot)
            if cis:
                t2[f"{label}|{bench}"] = {k: vars(c) for k, c in cis.items()}
                print(f"{label:<11}{bench:<11}" + "".join(f"{fmt(cis[k]):>24}" for k in cis))
    report["models"] = t2

    # 3. H1: E3 - E2, paired, and "largest gain on ScienceQA" ------------------------------------------------------
    print("\n== 3. H1: E3 minus E2, image mode (paired, mean over 2 seeds each), accuracy ==")
    print("   H1 predicts E3 - E2 > 0 on every benchmark, largest on ScienceQA")
    t3 = {}
    for scoring in ("strict", "lenient"):
        for bench in BENCHES + ("pope",):
            a, b = get(runs, bench, "E2", "image", scoring), get(runs, bench, "E3", "image", scoring)
            if a is None or b is None:
                continue
            ci = paired_difference(a, b, "accuracy", args.n_boot)
            t3[f"{scoring}|{bench}"] = {**vars(ci), "excludes_zero": ci.excludes_zero}
            print(f"{scoring:<8}{bench:<11}{fmt(ci):>26}{sig(ci)}")
    print("-- largest gain: (E3 - E2 on ScienceQA) minus (E3 - E2 on the other benchmark); H1 predicts > 0 --")
    for scoring in ("strict", "lenient"):
        sqa = (get(runs, "scienceqa", "E2", "image", scoring), get(runs, "scienceqa", "E3", "image", scoring))
        for other in ("textvqa", "pope"):
            oth = (get(runs, other, "E2", "image", scoring), get(runs, other, "E3", "image", scoring))
            if None in sqa or None in oth:
                continue
            ci = difference_of_gains((*sqa, "accuracy"), (*oth, "accuracy"), args.n_boot)
            t3[f"{scoring}|largest_gain_sqa_minus_{other}"] = {**vars(ci), "excludes_zero": ci.excludes_zero}
            print(f"{scoring:<8}ScienceQA - {other:<8}{fmt(ci):>26}{sig(ci)}")
    report["h1_e3_minus_e2"] = t3

    # 4. H3: blank-image (gray) drop -------------------------------------------------------------------------------
    print("\n== 4. H3: what the image adds, S_img - S_gray (paired), and the chance-normalised relative drop ==")
    print("   relative drop = (S_img - S_gray) / (S_img - chance); undefined when S_img is not above chance")
    t4 = {}
    for scoring in ("strict", "lenient"):
        for bench in BENCHES + ("pope",):
            for label in IMAGE_MODELS:
                img, gray = get(runs, bench, label, "image", scoring), get(runs, bench, label, "gray", scoring)
                if img is None or gray is None:
                    continue
                diff = paired_difference(gray, img, "accuracy", args.n_boot)          # S_img - S_gray
                rel, left_out = relative_drop(img, gray, args.n_boot)
                t4[f"{scoring}|{bench}|{label}"] = {"s_img_minus_s_gray": vars(diff), "relative_drop": vars(rel),
                                                    "left_out": left_out}
                print(f"{scoring:<8}{bench:<11}{label:<9} S_img - S_gray = {fmt(diff)}{sig(diff)}"
                      f"   relative = {rel.point:.3f} [{rel.lo:.3f}, {rel.hi:.3f}] (left out {left_out}/{args.n_boot})")

    print("-- H3 part 1: the drop on TextVQA / POPE minus the drop on ScienceQA (H3 predicts > 0) --")
    for scoring in ("strict", "lenient"):
        for label in IMAGE_MODELS:
            sqa = (get(runs, "scienceqa", label, "gray", scoring), get(runs, "scienceqa", label, "image", scoring))
            for other in ("textvqa", "pope"):
                oth = (get(runs, other, label, "gray", scoring), get(runs, other, label, "image", scoring))
                if None in sqa or None in oth:
                    continue
                ci = difference_of_gains((*oth, "accuracy"), (*sqa, "accuracy"), args.n_boot)
                t4[f"{scoring}|{label}|drop_{other}_minus_sqa"] = {**vars(ci), "excludes_zero": ci.excludes_zero}
                print(f"{scoring:<8}{label:<9}{other:<8}- ScienceQA {fmt(ci):>26}{sig(ci)}")

    print("-- H3 part 2: E3's drop minus E2's drop, same benchmark (H3 predicts > 0: E2 leans more on language priors) --")
    for scoring in ("strict", "lenient"):
        for bench in BENCHES + ("pope",):
            r = {lab: (get(runs, bench, lab, "gray", scoring), get(runs, bench, lab, "image", scoring)) for lab in ("E2", "E3")}
            if any(None in v for v in r.values()):
                continue
            s = (difference_samples(*r["E3"], "accuracy", args.n_boot)
                 - difference_samples(*r["E2"], "accuracy", args.n_boot))       # same resamples: paired items
            point = (paired_difference(*r["E3"], "accuracy", 1).point - paired_difference(*r["E2"], "accuracy", 1).point)
            ci = _ci(point, s)
            t4[f"{scoring}|{bench}|e3_drop_minus_e2_drop"] = {**vars(ci), "excludes_zero": ci.excludes_zero}
            print(f"{scoring:<8}{bench:<11}{fmt(ci):>26}{sig(ci)}")
    report["h3_gray"] = t4

    # 5. image models vs the text-only controls --------------------------------------------------------------------
    print("\n== 5. Image models (image mode) minus the text-only controls (no_image), accuracy, paired ==")
    t5 = {}
    for scoring in ("strict", "lenient"):
        for bench in BENCHES:
            for ctrl in TEXT_ONLY:
                base = get(runs, bench, ctrl, "no_image", scoring)
                if base is None:
                    continue
                for label in IMAGE_MODELS:
                    res = get(runs, bench, label, "image", scoring)
                    if res is None:
                        continue
                    ci = paired_difference(base, res, "accuracy", args.n_boot)
                    t5[f"{scoring}|{bench}|{label}_minus_{ctrl}"] = {**vars(ci), "excludes_zero": ci.excludes_zero}
                    print(f"{scoring:<8}{bench:<11}{label:<8} - {ctrl:<10}{fmt(ci):>26}{sig(ci)}")
    report["vs_text_only"] = t5

    # 6. rank ablation ---------------------------------------------------------------------------------------------
    print("\n== 6. LoRA rank, image mode: rank 4 (one seed), rank 16 = E3 (two seeds), rank 64 (one seed) ==")
    t6 = {}
    for scoring in ("strict", "lenient"):
        for bench in BENCHES:
            row = {}
            for label, key in (("rank 4", "4"), ("E3", "16"), ("rank 64", "64")):
                res = get(runs, bench, label, "image", scoring)
                if res is not None:
                    row[key] = vars(bootstrap(res, "accuracy", args.n_boot))
            if row:
                t6[f"{scoring}|{bench}"] = row
                print(f"{scoring:<8}{bench:<11}" + "   ".join(
                    f"r{k}: {v['point']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]" for k, v in row.items()))
    report["rank"] = t6

    out = Path(args.eval_dir) / "sqa_textvqa_analysis.json"
    json.dump(report, open(out, "w"), indent=2, default=float)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
