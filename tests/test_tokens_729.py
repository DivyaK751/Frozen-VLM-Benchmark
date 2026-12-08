"""The 729-token (no pooling) variant: the image-token count must follow pool_grid everywhere.

Training (formatter, data loader) and evaluation must put exactly pool_grid ** 2 placeholders in every
prompt, and evaluation must read pool_grid from the run's saved config. The formatter tests use the real
Qwen tokenizer and the pilot data; they are skipped when either is not available locally.
"""
import json
import sys
import tempfile
import warnings
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
warnings.simplefilter("ignore")

from src.config import IMAGE_PAD_ID, IGNORE_INDEX, NUM_IMAGE_TOKENS, VISION_END_ID, VISION_START_ID  # noqa: E402
from src.eval.generate import EvalDataset, run_pool_grid  # noqa: E402
from src.model.pooling import pool_patches  # noqa: E402
from src.train.config import TrainConfig  # noqa: E402

N729 = 27 * 27


def _tokenizer_or_skip():
    try:
        from src.data.formatting import get_tokenizer
        return get_tokenizer()
    except Exception as e:  # no network and no local copy
        pytest.skip(f"Qwen tokenizer not available: {e}")


def _pilot(stage):
    p = REPO / "data" / "pilot" / f"stage{stage}_overfit_100.json"
    if not p.exists():
        pytest.skip(f"{p} not found")
    return json.load(open(p))


def _image_positions(ids):
    return [i for i, t in enumerate(ids) if t == IMAGE_PAD_ID]


def test_pooling_to_full_grid_is_identity():
    x = torch.randn(2, N729, 8)
    assert torch.equal(pool_patches(x, 27), x)          # 729 tokens = every patch, unchanged and in order
    assert pool_patches(x, 13).shape == (2, NUM_IMAGE_TOKENS, 8)


@pytest.mark.parametrize("stage", [1, 2])
def test_formatter_puts_729_contiguous_image_tokens(stage):
    _tokenizer_or_skip()
    from src.data.formatting import format_example

    for ex in _pilot(stage)[:20]:
        conv = ex["conversations"]
        big, small = format_example(conv, stage, num_image_tokens=N729), format_example(conv, stage)
        pos = _image_positions(big["input_ids"])
        assert len(pos) == N729 and pos[-1] - pos[0] == N729 - 1
        assert big["input_ids"][pos[0] - 1] == VISION_START_ID and big["input_ids"][pos[-1] + 1] == VISION_END_ID
        assert all(big["labels"][i] == IGNORE_INDEX for i in pos)          # image tokens are never trained on
        # apart from the longer image block, the text and its labels are identical to the 169-token version
        strip = lambda out: ([t for t in out["input_ids"] if t != IMAGE_PAD_ID],  # noqa: E731
                             [l for t, l in zip(out["input_ids"], out["labels"]) if t != IMAGE_PAD_ID])
        assert strip(big) == strip(small)
        inf = format_example(conv, stage, inference=True, num_image_tokens=N729)
        assert len(_image_positions(inf["input_ids"])) == N729
        txt = format_example(conv, stage, text_only=True, num_image_tokens=N729)
        assert not _image_positions(txt["input_ids"])                      # text-only ignores the count


def test_formatter_rejects_a_mismatched_count():
    _tokenizer_or_skip()
    from src.data.formatting import format_example

    conv = [{"from": "human", "value": "<image>\nWhat is <|image_pad|> this?"}, {"from": "gpt", "value": "A cat."}]
    with pytest.raises(ValueError):
        format_example(conv, 2, num_image_tokens=N729)


def test_dataloader_follows_num_image_tokens():
    _tokenizer_or_skip()
    _pilot(2)
    from src.data.loader import get_dataloader

    for n in (NUM_IMAGE_TOKENS, N729):
        dl = get_dataloader(2, "overfit", batch_size=2, shuffle=False, num_workers=0, data_root=str(REPO / "data"),
                            num_image_tokens=n)
        batch = next(iter(dl))
        assert ((batch["input_ids"] == IMAGE_PAD_ID).sum(1) == n).all()


def test_train_script_passes_pool_grid_squared():
    src = (REPO / "scripts" / "train.py").read_text()
    assert "num_image_tokens=cfg.pool_grid ** 2" in src


def test_eval_reads_pool_grid_from_the_run():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "a" / "final").mkdir(parents=True)
        json.dump({"pool_grid": 27}, open(d / "a" / "final" / "config.json", "w"))
        (d / "b").mkdir()
        json.dump({"pool_grid": 27}, open(d / "b" / "config.json", "w"))       # run without final/ yet
        (d / "c" / "final").mkdir(parents=True)
        json.dump({"name": "old run"}, open(d / "c" / "final" / "config.json", "w"))
        assert run_pool_grid(d / "a") == 27 and run_pool_grid(d / "b") == 27
        assert run_pool_grid(d / "c") == 13                                      # older runs: the 169-token default
        assert run_pool_grid(d / "missing") == 13 and run_pool_grid(None) == 13


def test_eval_dataset_default_formatter_uses_the_count():
    _tokenizer_or_skip()
    from PIL import Image
    from src.eval.tasks import TASKS

    row = {"question": "Is there a dog in the image?", "answer": "no", "category": "random",
           "image_source": "COCO_val2014_000000000001", "image": Image.new("RGB", (64, 64))}
    fake_pre = lambda ims: torch.zeros(len(ims), 3, 8, 8)                      # noqa: E731
    for n in (NUM_IMAGE_TOKENS, N729):
        ds = EvalDataset([row], [0], TASKS["pope"], "gray", None, fake_pre, lambda: row["image"], num_image_tokens=n)
        assert int((ds[0]["input_ids"] == IMAGE_PAD_ID).sum()) == n


def test_729_configs_change_only_the_token_count():
    load = lambda f: TrainConfig.from_json(REPO / "configs" / f).to_dict()     # noqa: E731
    for base, var, extra in (("e1_stage1.json", "e1_stage1_729.json", set()),
                             ("e2_stage2_projector.json", "e2_stage2_projector_729.json", {"init_projector"}),
                             ("e3_stage2_lora.json", "e3_stage2_lora_729.json", {"init_projector"})):
        a, b = load(base), load(var)
        assert b["pool_grid"] == 27 and a["pool_grid"] == 13
        diff = {k for k in a if a[k] != b[k]}
        assert diff <= {"name", "output_dir", "pool_grid", "micro_batch_size", "grad_accum"} | extra, diff
        assert a["micro_batch_size"] * a["grad_accum"] == b["micro_batch_size"] * b["grad_accum"]   # same effective batch
