"""Lenient scoring rules (src/eval/lenient.py) and the ScienceQA/TextVQA analysis on synthetic records."""

import json
import subprocess
import sys
from pathlib import Path

from src.eval import lenient

ROOT = Path(__file__).resolve().parents[1]


def test_pope_rule_is_llava_eval_pope():
    assert lenient.pope_answer("Yes, there is a snowboard in the image.") == "yes"
    assert lenient.pope_answer("There is a cup in the image.") == "yes"          # no "no"/"not": yes
    assert lenient.pope_answer("No, there is no dog.") == "no"
    assert lenient.pope_answer("There is not a dog in the image.") == "no"
    assert lenient.pope_answer("A man riding a bike. No helmet.") == "yes"       # first sentence only
    assert lenient.pope_answer("Nothing here") == "yes"                          # whole words only, as LLaVA


def test_pope_rule_matches_analyze_pope():
    sys.path.insert(0, str(ROOT / "scripts"))
    import analyze_pope
    for text in ("Yes.", "no", "There is no cup", "I see a cup, not a dog."):
        assert analyze_pope.lenient_answer(text) == lenient.pope_answer(text)


def test_sqa_letter_first_then_option_text():
    choices = ["Vermont", "New Hampshire", "Maine"]
    assert lenient.sqa_choice("B.", choices) == 1                                 # strict rule still wins
    assert lenient.sqa_choice("The name of the colony shown is New Hampshire.", choices) == 1
    assert lenient.sqa_choice("It is Maine or Vermont.", choices) is None         # two options: still a failure
    assert lenient.sqa_choice("The capital is Concord.", choices) is None
    assert lenient.sqa_choice("Hampshire is shown", ["Hampshire", "New Hampshire"]) == 0
    assert lenient.sqa_choice("New Hampshire is shown", ["Hampshire", "New Hampshire"]) == 1   # longer option wins


def test_textvqa_containment_with_official_normalisation():
    answers = ["ale", "sublimely self-righteous ale", "stone", "ale", "self righteous", "ale", "ale", "ale", "ale", "ale"]
    assert lenient.textvqa_accuracy("This is a self-righteous beer.", answers) > 0
    assert lenient.textvqa_accuracy("Dakota Digital", ["dakota digital"] * 10) == 1.0
    assert lenient.textvqa_accuracy("A camera", ["dakota digital"] * 10) == 0.0
    # equals the strict VQA accuracy when the output is exactly a human answer
    from src.eval.tasks import vqa_accuracy
    assert lenient.textvqa_accuracy("ale", answers) == vqa_accuracy("ale", answers)[0]


def _write(path, recs):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in recs))


def test_analysis_script_runs(tmp_path):
    choices = {i: ["yes", "no"] if i % 2 else ["red", "blue", "green"] for i in range(40)}
    (tmp_path / "scienceqa_choices.json").write_text(json.dumps(choices))
    names = {"e2_seed0": ("image", "gray", "no_image"), "e2_seed1": ("image", "gray", "no_image"),
             "e3_seed0": ("image", "gray"), "e3_seed1": ("image", "gray"), "e0": ("no_image",),
             "zeroshot_text_only": ("no_image",), "a1_rank4": ("image", "gray"), "a2_rank64": ("image", "gray")}
    for k, (name, modes) in enumerate(names.items()):
        for m, mode in enumerate(modes):
            sqa, tv, pope = [], [], []
            for i in range(40):
                ok = (i + k + m) % 3 == 0
                n = len(choices[i])
                sqa.append({"idx": i, "gold": 0, "n_choices": n, "output": choices[i][0] if ok else "B.",
                            "pred": None, "score": 0.0, "format_failure": ok})
                tv.append({"idx": i, "answers": ["stop"] * 10, "output": "it says stop" if ok else "a sign",
                           "pred": "", "score": 0.0, "format_failure": False})
                gold = "yes" if i % 2 else "no"
                pope.append({"idx": i, "gold": gold, "split": "random", "output": "Yes." if ok else "No.",
                             "pred": "yes" if ok else "no", "score": float((gold == "yes") == ok),
                             "format_failure": False, "pred_yes": ok, "said_yes": ok})
            _write(tmp_path / name / mode / "scienceqa.jsonl", sqa)
            _write(tmp_path / name / mode / "textvqa.jsonl", tv)
            _write(tmp_path / name / mode / "pope.jsonl", pope)
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze_sqa_textvqa.py"), "--eval_dir", str(tmp_path),
                          "--n_boot", "50"], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    report = json.loads((tmp_path / "sqa_textvqa_analysis.json").read_text())
    assert {"runs", "models", "h1_e3_minus_e2", "h3_gray", "vs_text_only", "rank"} <= set(report)
    assert "lenient|largest_gain_sqa_minus_textvqa" in report["h1_e3_minus_e2"]
