# Frozen-VLM-Benchmark

A small vision-language model built from frozen parts: SigLIP 2 So400m (384 px, 729 patches pooled to 13×13 = 169 visual tokens),
a trained 2-layer MLP projector, and Qwen2.5-0.5B-Instruct. Stage 1 (**E1**) trains the projector on 558K image–caption pairs. Stage 2
instruction-tunes on LLaVA-Instruct-150K, either the projector only (**E2**) or the projector plus LoRA (**E3**). The controls are **E0**
(LoRA, the same conversations, no images) and zero-shot Qwen. The ablations are LoRA rank 4 and 64, and a 729-token variant.
Benchmarks: ScienceQA-IMG (test), TextVQA (val) and POPE, each with real, gray and no images.

| Doc | Contents |
|---|---|
| [E1_E2_IMPLEMENTATION.md](E1_E2_IMPLEMENTATION.md) | **Start here.** Decisions, every run's exact command, all results tables (§4, §8.3, §8.4.1, §11.2) |
| [DATA_PIPELINE.md](DATA_PIPELINE.md) | Data loading and formatting |
| [TRAINING.md](TRAINING.md) | Model, training loop, configs |
| [EVAL.md](EVAL.md) | Evaluation harness, scoring, bootstrap CIs |
| [GCP_RUNBOOK.md](GCP_RUNBOOK.md) | Running jobs on Vertex AI GPUs |
| [abstract.md](abstract.md) | Hypotheses (H1–H3) and the pre-registered analysis plan |

## 1. Setup

Tested with Python 3.11 on macOS, Linux and Windows (Git Bash).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install matplotlib pytest          # only for the figures and the tests
python -m pytest tests -q              # CPU only, no downloads: expect 54 passed
```

**Data (optional, only to train or to re-run the overfit or pilot checks).** `data/` and `outputs/` are git-ignored. Each machine
downloads its own copy:

```bash
python scripts/download_pilot.py       # 10K-example pilot per stage (about 2 GB) into data/pilot/
python scripts/make_subsets.py         # 100-example overfit sets
```

The full training data is too large for git (27 GB of pretraining images, 19 GB of COCO), so it is not in the repo. Download it from
the sources below.

## 2. External data, models and outputs (not in this repo)

| What | Where |
|---|---|
| Vision encoder | [google/siglip2-so400m-patch14-384](https://huggingface.co/google/siglip2-so400m-patch14-384) (downloaded automatically) |
| Language model | [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (downloaded automatically) |
| Stage 1 data | [liuhaotian/LLaVA-Pretrain](https://huggingface.co/datasets/liuhaotian/LLaVA-Pretrain) (`blip_laion_cc_sbu_558k.json`, `images.zip`) |
| Stage 2 data | [liuhaotian/LLaVA-Instruct-150K](https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K) + [COCO train2017 images](http://images.cocodataset.org/zips/train2017.zip) |
| Benchmarks | [lmms-lab/ScienceQA](https://huggingface.co/datasets/lmms-lab/ScienceQA) (`ScienceQA-IMG`, test), [lmms-lab/textvqa](https://huggingface.co/datasets/lmms-lab/textvqa) (validation), [lmms-lab/POPE](https://huggingface.co/datasets/lmms-lab/POPE) (test), all downloaded automatically |
| Trained weights, training logs, per-question eval outputs | Google Cloud bucket `gs://build-a-small-vlm-data/` (`runs/<run>/final/` = `projector.pt` + `lora/`; `runs/<run>/train_log.jsonl`; `eval/<name>/<mode>/<benchmark>.jsonl`). **Access is limited to project members.** The files in results/ are the committed outputs of the §3.3 commands, so every table and figure can be checked without bucket access. | 

No model weights, credentials or datasets are committed. `results/` holds only the small derived outputs: analysis text and JSON,
metrics and figures.

## 3. Reproducing each result

**GPU:** "Yes" means an NVIDIA GPU with about 40 GB of memory. All runs used a single Spot A100 40 GB on Vertex AI. "No" means a laptop
CPU is enough.

| Result | Committed output | GPU? |
|---|---|---|
| Training-loss table (E1, E2, E3, E0, rank 4/64) | [E1_E2_IMPLEMENTATION.md §4](E1_E2_IMPLEMENTATION.md) | **Yes** (training: ~1–3 A100-hours per Stage 2 run) |
| Fig. loss curves E2 vs E3 vs E0 | `results/figures/loss_e2_e3_e0.{png,svg}` | No (reads the training logs) |
| Fig. loss curves by LoRA rank | `results/figures/loss_rank.{png,svg}` | No (reads the training logs) |
| POPE table (H2, H3) | `results/pope_analysis.{txt,json}` | No from saved answers; **Yes** to regenerate them |
| ScienceQA / TextVQA table (H1, H3, rank) | `results/sqa_textvqa_analysis.{txt,json}` | No from saved answers; **Yes** to regenerate them |
| Fig. main results, lenient vs strict per model | `results/figures/results_bars.{pdf,png}` | No |
| 169 vs 729 tokens table, strict and lenient with paired CIs | `results/tokens_729_analysis.txt` | No from saved answers; **Yes** to regenerate them |
| 169 vs 729 tokens slide figure | `results/eval_metrics/*.json`, `results/figures/tokens_169_vs_729*.{png,svg}` | No for the figure; **Yes** for training and evaluation |

### 3.1 Training (GPU)

Every run is 1 epoch: Stage 1 uses an effective batch of 256 (2,180 steps), Stage 2 an effective batch of 128 (1,232 steps). On a local GPU:

```bash
python scripts/train.py --config configs/e1_stage1.json                                    # E1 (Stage 1)
P=outputs/e1_stage1/final/projector.pt
python scripts/train.py --config configs/e2_stage2_projector.json --seed 0 --init_projector $P --output_dir outputs/e2_seed0
python scripts/train.py --config configs/e2_stage2_projector.json --seed 1 --init_projector $P --output_dir outputs/e2_seed1
python scripts/train.py --config configs/e3_stage2_lora.json      --seed 0 --init_projector $P --output_dir outputs/e3_seed0
python scripts/train.py --config configs/e3_stage2_lora.json      --seed 1 --init_projector $P --output_dir outputs/e3_seed1
python scripts/train.py --config configs/e0_text_only_lora.json                                --output_dir outputs/e0
python scripts/train.py --config configs/e3_stage2_lora.json --lora_rank 4  --lora_alpha 8   --init_projector $P --output_dir outputs/a1_rank4
python scripts/train.py --config configs/e3_stage2_lora.json --lora_rank 64 --lora_alpha 128 --init_projector $P --output_dir outputs/a2_rank64
```

729-token variant: the same commands with `configs/e1_stage1_729.json`, `e2_stage2_projector_729.json` and `e3_stage2_lora_729.json`
(seed 0). Each Stage 2 run starts from the 729-token E1 projector. E1-729 runs with its config as is (micro-batch 8 × 32); E2-729 and E3-729 add `--micro_batch_size 4 --grad_accum 32`.

On Vertex AI, wrap each command as `SPOT=1 bash scripts/cloud/launch_vertex.sh run NAME DATA -- <command>`
([GCP_RUNBOOK.md](GCP_RUNBOOK.md); the exact commands used are in [E1_E2_IMPLEMENTATION.md](E1_E2_IMPLEMENTATION.md) §6.2 and §11).
Re-running an identical command resumes from the last checkpoint.

### 3.2 Evaluation (GPU, ~15 min per model on an A100)

Writes the per-question answers to `<out_dir>/<name>/<mode>/<benchmark>.jsonl`:

```bash
for r in e2_seed0 e2_seed1 e3_seed0 e3_seed1; do
  python scripts/evaluate.py --run_dir outputs/$r --name $r --modes image gray no_image --out_dir outputs/eval
done
python scripts/evaluate.py --run_dir outputs/a1_rank4  --name a1_rank4  --modes image gray --out_dir outputs/eval
python scripts/evaluate.py --run_dir outputs/a2_rank64 --name a2_rank64 --modes image gray --out_dir outputs/eval
python scripts/evaluate.py --run_dir outputs/e0 --name e0 --modes no_image --out_dir outputs/eval
python scripts/evaluate.py --name zeroshot_text_only --modes no_image --out_dir outputs/eval          # no --run_dir
python scripts/evaluate.py --run_dir outputs/e2_729_seed0 --name e2_729_seed0 --modes image --out_dir outputs/eval
python scripts/evaluate.py --run_dir outputs/e3_729_seed0 --name e3_729_seed0 --modes image --out_dir outputs/eval
```

### 3.3 Tables and figures (no GPU)

From your own `outputs/eval`, or from the saved project outputs (`gcloud storage rsync -r gs://build-a-small-vlm-data/eval ../eval_local`):

```bash
# POPE table -> results/pope_analysis.*
python scripts/analyze_pope.py --eval_dir ../eval_local > results/pope_analysis.txt
cp ../eval_local/pope_analysis.json results/

# ScienceQA / TextVQA table -> results/sqa_textvqa_analysis.* (the first run downloads ScienceQA once for the option texts)
python scripts/analyze_sqa_textvqa.py --eval_dir ../eval_local > results/sqa_textvqa_analysis.txt
cp ../eval_local/sqa_textvqa_analysis.json results/

# Main results figure (lenient bars with CIs, strict diamonds): numbers copied from the two analysis outputs above
python scripts/make_fig_results.py

# 169 vs 729 table: strict and lenient scores, paired 729 - 169 differences with 95% CIs
python scripts/analyze_tokens_729.py --eval_dir ../eval_local > results/tokens_729_analysis.txt

# 169 vs 729 slide figure: reads the committed results/eval_metrics/*.json (copies of each run's image/metrics.json)
python scripts/plot_tokens.py

# Loss-curve figures: copy the training logs first
for r in e2_seed0_lr1e-4 e2_seed1 e3_seed0 e3_seed1 e0 a1_rank4 a2_rank64; do
  gcloud storage cp gs://build-a-small-vlm-data/runs/$r/train_log.jsonl ../runs_local/$r/train_log.jsonl
done
python scripts/plot_loss.py --runs_dir ../runs_local --out_dir results/figures
```

The bootstrap CIs use 1,000 resamples with a fixed seed, so re-running the scripts reproduces the committed numbers exactly. Pass
`--n_boot 200` for a faster, rougher run.
