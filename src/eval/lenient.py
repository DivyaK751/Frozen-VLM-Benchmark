"""Lenient (secondary) scoring of saved outputs: one set of rules for every benchmark and every analysis.

The strict score in each record (src/eval/tasks.py + parsing.py) stays the main result. The lenient score
separates "wrong answer" from "right answer in the wrong format" (E2 and the LoRA models often answer in
full sentences). Every analysis script imports these functions, so all lenient numbers in the report come
from the same rules:

POPE       LLaVA's eval_pope.py rule (used since Dec 5 in scripts/analyze_pope.py): keep the first sentence,
           drop commas; if it contains the word "no", "No" or "not" the answer is "no", otherwise "yes".
           "There is a cup in the image." counts as "yes". Never a format failure.
ScienceQA  the strict letter parser first (parsing.parse_choice). If the output names no option letter, look
           for the option TEXT in the output (lower-case, punctuation removed, whole words). Exactly one option
           found, after dropping options whose text sits inside a longer found option, gives the answer;
           otherwise it is still a format failure. Needs each question's choices (not in the JSONL), joined
           back by the record's "idx" (the row index in lmms-lab/ScienceQA, ScienceQA-IMG, test).
TextVQA    official VQA accuracy (leave-one-out over the 10 human answers, min(1, matches/3)) with the same
           EvalAIAnswerProcessor normalisation as the strict score, but a human answer also matches when it
           appears as whole words inside the normalised output ("this is self righteous beer" matches
           "self righteous"). A wordy model gets more chances to contain an answer by luck, so compare a model
           with itself on the gray image (the gray run measures that luck).
"""

import re
import statistics

from src.eval.parsing import parse_choice
from src.eval.vqa_normalize import EvalAIAnswerProcessor

_normalizer = EvalAIAnswerProcessor()
_NON_WORD = re.compile(r"[^\w\s]")


# --------------------------------------------------------------------------------------------- POPE

def pope_answer(output):
    """'yes' or 'no' by the LLaVA eval_pope.py rule."""
    words = output.split(".")[0].replace(",", "").split()
    return "no" if ("No" in words or "no" in words or "not" in words) else "yes"


def pope_record(r):
    pred = pope_answer(r["output"])
    return {**r, "pred": pred, "score": float(pred == r["gold"]), "format_failure": False,
            "pred_yes": pred == "yes", "said_yes": pred == "yes"}


# --------------------------------------------------------------------------------------------- ScienceQA

def _words(text):
    return " ".join(_NON_WORD.sub(" ", str(text).lower()).split())


def _contains(hay, needle):
    return bool(needle) and re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", hay) is not None


def sqa_choice(output, choices):
    """Option index from the letter (strict rule) or, failing that, from the option text; None if neither."""
    idx = parse_choice(output, len(choices))
    if idx is not None:
        return idx
    out = _words(output)
    found = [i for i, c in enumerate(choices) if _contains(out, _words(c))]
    # "New Hampshire" found should not also count "Hampshire"
    found = [i for i in found if not any(j != i and _words(choices[i]) != _words(choices[j])
                                         and _contains(_words(choices[j]), _words(choices[i])) for j in found)]
    return found[0] if len(found) == 1 else None


def sqa_record(r, choices):
    idx = sqa_choice(r["output"], choices)
    return {**r, "pred": None if idx is None else chr(ord("A") + idx),
            "score": float(idx == r["gold"]), "format_failure": idx is None}


# --------------------------------------------------------------------------------------------- TextVQA

def textvqa_accuracy(output, answers):
    """Leave-one-out VQA accuracy where a human answer matches if it equals, or appears inside, the output."""
    pred = _normalizer(output)
    gts = [_normalizer(a) for a in answers]
    hit = [g == pred or _contains(pred, g) for g in gts]
    accs = []
    for i in range(len(gts)):
        accs.append(min(1.0, sum(h for j, h in enumerate(hit) if j != i) / 3))
    return statistics.mean(accs)


def textvqa_record(r):
    return {**r, "score": textvqa_accuracy(r["output"], r["answers"])}
