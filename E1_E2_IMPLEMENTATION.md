# E1 and E2: what was done and decided, and how to run E3, E0, the ablation and evaluation

*Last updated Nov 29, 2026, after E1 and E2 (both seeds) finished. Written for teammates and for any AI assistant helping them.
Read this first; details live in `abstract.md`, `TRAINING.md`, `EVAL.md`, `GCP_RUNBOOK.md`.*

## 1. The project in one paragraph

Frozen SigLIP 2 So400m (384 px, 729 patches, adaptive average pooling to 13×13 = **169 visual tokens**) → trained 2-layer MLP projector
(1152→896, 1,836,800 params) → Qwen2.5-0.5B-Instruct. **Stage 1 (E1)** trains the projector on 558K image–caption pairs.
**Stage 2** instruction-tunes on LLaVA-Instruct-150K in two ways that differ only in LoRA: **E2** projector only, **E3** projector + LoRA
(rank 16, α 32, all 7 linear layers per block). Controls: **E0** (LoRA, same conversations, no images) and the **zero-shot** text-only Qwen.
Ablation: LoRA rank 4 and 64. Benchmarks: ScienceQA-IMG (test), TextVQA (val), POPE (random / popular / adversarial).

## 2. Status

| Item | Status | Output (all under `gs://build-a-small-vlm-data/`) |
|---|---|---|
| E1, Stage 1 (558K, 1 epoch) | ✅ done | `runs/e1_stage1/final/projector.pt` (**start of every Stage 2 run**) |
| Stage 2 projector learning-rate test | ✅ done: **1e-4** chosen | `runs/e2_seed0_lr2e-5` (loser, keep for the report) |
| E2 seed 0 | ✅ done | `runs/e2_seed0_lr1e-4` (evaluate it as `--name e2_seed0`) |
| E2 seed 1 | ✅ done | `runs/e2_seed1` |
| Zero-shot baseline, E2 evaluation, E2 describe outputs | to do (no-LoRA owner) | `eval/` |
| E3 seeds 0 and 1 | ✅ done (Dec 2, 4 × 32) | `runs/e3_seed0`, `runs/e3_seed1` |
| E0 (text-only control) | ✅ done (Dec 2, 8 × 16) | `runs/e0` |
| Ablation: LoRA rank 4 and 64 | ✅ done (Dec 2, α = 2 × rank, 4 × 32) | `runs/a1_rank4`, `runs/a2_rank64` |
| E3 / E0 / ablation evaluation, E3 describe outputs | to do | `eval/` |

## 3. Decisions already made (do not change without the team)

- **Every training run is 1 epoch.** Stage 2 = 157,712 conversations (the "150K" file really has 157,712), **effective batch 128**, so
  **1,232 steps** for every Stage 2 run (E2, E3, E0, ablation). The abstract requires the same data, steps and hyperparameters for E2 and E3.
- **Stage 2 projector learning rate = 1e-4** (in `configs/e2_stage2_projector.json` and `configs/e3_stage2_lora.json`). LoRA learning rate 2e-4.
- **How 1e-4 was chosen** (state this in the report): full E2 seed 0 at 2e-5 and at 1e-4, same seed and batch order; rule fixed before the
  runs: lower mean training loss over the last 100 steps (the 10 logged values at steps 1140–1230) wins, a difference under 0.01 is a tie.
  Training loss counts as held-out here because training is 1 epoch (each batch's loss is computed before the model trains on it).
  Benchmarks were never used for the choice. Result: 2e-5 → 1.73098, **1e-4 → 1.68605** (lower at every one of the 10 points).
  Values tested: {2e-5, 1e-4} only.
- **Micro-batch is a memory setting, not a hyperparameter.** `micro_batch_size × grad_accum` must equal **128**; the split may differ
  between runs (the loss is token-normalised, so 8 × 16 and 4 × 32 give the same update; `tests/test_train.py` checks the product).
  E2 uses 8 × 16, E3 and the ablation 4 × 32, E0 8 × 16 (measured Nov 30, §6.1).
- **Ablation `lora_alpha` = 2 × rank** (8 for rank 4, 128 for rank 64), so α/rank = 2 as in E3 (rank 16, α 32) and only the rank
  (capacity) changes. Keeping α = 32 would change the LoRA scale 16-fold between rank 4 (×8) and rank 64 (×0.5) and confound rank
  with step size. Caveat for the report: rsLoRA (Kalajdzievski, 2023) argues the scale should go as 1/√rank, so no choice separates
  capacity from update size perfectly.
- Seeds {0, 1} for E2 and E3. For E2, the seed changes only the batch order (projector starts from E1, no LoRA, no dropout).
- 169 visual tokens everywhere; gray image as the main blank-image test; greedy decoding.

## 4. Results so far

| Run | LR | Seed | Mean loss, steps 1140–1230 | Final step loss | Training time | Peak memory |
|---|---|---|---|---|---|---|
| E1 | 1e-3 | 0 | (loss ≈ 3.15 around step 900) | 2.96 | 1.75 h (2,180 steps) | 29.9 GB |
| E2 (LR test loser) | 2e-5 | 0 | 1.73098 | 1.74 | 1.15 h | 31.21 GB |
| **E2 seed 0** | 1e-4 | 0 | **1.68605** | 1.70 | 1.17 h | 31.21 GB |
| **E2 seed 1** | 1e-4 | 1 | **1.68268** | 1.71 | 1.15 h | 31.21 GB |
| **E3 seed 0** (r 16, α 32) | 1e-4 / 2e-4 | 0 | **1.46841** | 1.49 | 2.91 h | 22.33 GB |
| **E3 seed 1** (r 16, α 32) | 1e-4 / 2e-4 | 1 | **1.46422** | 1.48 | 2.50 h† | 22.34 GB |
| **E0** text only (r 16, α 32) | – / 2e-4 | 0 | **1.51043** | 1.53 | 1.40 h | 36.09 GB |
| **A1** (r 4, α 8) | 1e-4 / 2e-4 | 0 | **1.52192** | 1.54 | 2.45 h† | 22.17 GB |
| **A2** (r 64, α 128) | 1e-4 / 2e-4 | 0 | **1.41509** | 1.44 | 2.87 h | 22.97 GB |

The learning-rate effect (0.045) is about 13× the seed-to-seed difference (0.0034). No E1/E2 run was preempted.

LoRA runs (Dec 2; LR = projector / LoRA): † = Spot-preempted and resumed (E3 seed 1 from step 100, A1 from step 200), so the time is the
last session only. E3 is ~8.6 s/step at micro-batch 4 (E2: 3.3 s/step at 8). Training loss only, not benchmark results: E3 − E2 ≈ −0.22
(≈ 50× the E3 seed spread of 0.004); rank 4 → 16 → 64 gives 1.522 → 1.466 → 1.415. E0 (no images) ends below E2, so part of E3's lower
loss may be language style rather than image use: the blank-image tests (H3) check this.

## 5. Google Cloud: access and setup

| Item | Value |
|---|---|
| Project | `build-a-small-vlm` (number 857796757601), Columbia organisation |
| Region | `us-central1` for everything |
| Bucket | `gs://build-a-small-vlm-data` |
| Image | `us-central1-docker.pkg.dev/build-a-small-vlm/vlm/train:latest` (rebuild only if `requirements.txt` or the Dockerfile change) |
| GPU | **Spot A100 40 GB** (`a2-highgpu-1g`), quota 8. On-demand A100 quota 0; on-demand L4 failed on capacity |
| Access | dk3480, lk3068, rs4764 (@columbia.edu) have **Editor**: can run jobs and read/write/**delete** the bucket. Do not overwrite `runs/e1_stage1`, `runs/e2_*` |
| Credit | Jobs spend this project's credit (owner: vw2317). Tell the owner before long runs |

**One-time setup on your machine** (Git Bash, repo root, Python 3.11 venv with `pip install -r requirements.txt`):

```bash
gcloud auth login                      # your Columbia account
gcloud config set project build-a-small-vlm
git checkout main && git pull
export PROJECT=build-a-small-vlm BUCKET=build-a-small-vlm-data   # set in every new terminal
python -m pytest tests -q              # expect 40 passed
```

**Bucket layout:** `raw/pretrain/` (558K JSON + 27 GB `images.zip`), `raw/instruct/llava_instruct_150k.json`, `raw/coco/train2017.zip`
(19 GB), `processed/image_checks/bad_images.json`, `pilot_data/` (**200-example** files stored under `*_10k.json` names + 100-example overfit
sets), `runs/<name>/` (training outputs), `eval/` (evaluation outputs), `jobs/train/code.tgz` (code uploaded by each launch).

## 6. How to run E3, E0 and the ablation

### 6.1 Tune the micro-batch first (cheap, ~15 min, one job per value)

LoRA needs more memory than E2, so 8 may not fit. On the 200 pilot examples:

```bash
SPOT=1 DISK_GB=100 bash scripts/cloud/launch_vertex.sh run tune3_mb8 pilot -- python scripts/train.py --config configs/e3_stage2_lora.json --split pilot --micro_batch_size 8 --grad_accum 1 --max_steps 30 --init_projector /gcs/build-a-small-vlm-data/runs/e1_stage1/final/projector.pt --output_dir /gcs/build-a-small-vlm-data/runs/tune3_mb8
```

Read `peak_mem_gb` (log commands in §7). **The pilot underestimates the worst case**: its longest conversation is 883 tokens, the full
data's longest is 1,124 (batches are padded to their longest member). Worst case for the full data:

> worst ≈ 2 + (pilot peak − 2) × 1.27  (1.27 = 1128 / 888, the padded lengths)

Use the micro-batch only if *worst* is under about 37 GB. Check: E2 at micro-batch 8 had pilot peak 24.89 → predicted 31.1 → measured 31.21.
If 8 is too big, try 4 (then `--grad_accum 32`) or `--gradient_checkpointing true` (slower). For **E0**, tune the same way with
`configs/e0_text_only_lora.json` (no images, so sequences are 169 tokens shorter; 16 may fit). For **rank 64**, check memory too.

Then put the chosen values into the config (`micro_batch_size`, `grad_accum`, product 128), run the tests, commit, so the repo records them.

**Results (Nov 30, 30 steps on the pilot, Spot A100 40 GB; outputs in `runs/tune*`):**

| Run | Micro-batch | Pilot peak | Predicted worst (full data) | Verdict |
|---|---|---|---|---|
| E3, rank 16 | 8 | 33.80 GB | 42.4 GB | too big |
| E3, rank 64 | 8 | 34.39 GB | 43.1 GB | too big |
| E0 | 16 | out of memory on the pilot (in the loss over the 151K-token vocabulary) | — | too big |
| **E3, rank 16** | **4** (× 32) | 17.25 GB | 21.4 GB | **chosen** (E3 and rank 4) |
| **E3, rank 64** | **4** (× 32) | 17.69 GB | 21.9 GB | **chosen** |
| **E0** | **8** (× 16) | 27.41 GB | ≈ 35.8 GB* | **chosen**, closest to the limit |

*E0 has no image tokens, so its padded lengths grow by about 1.33 (≈ 960 / 720), not 1.27. If E0 runs out of memory on the full data, rerun
the same command with `--micro_batch_size 4 --grad_accum 32` and a new output dir.

### 6.2 Full runs (about 1.3 h each; run seeds at the same time; do not edit the repo between launches)

```bash
SPOT=1 bash scripts/cloud/launch_vertex.sh run e3s0 stage2 -- python scripts/train.py --config configs/e3_stage2_lora.json --seed 0 --init_projector /gcs/build-a-small-vlm-data/runs/e1_stage1/final/projector.pt --output_dir /gcs/build-a-small-vlm-data/runs/e3_seed0
SPOT=1 bash scripts/cloud/launch_vertex.sh run e3s1 stage2 -- python scripts/train.py --config configs/e3_stage2_lora.json --seed 1 --init_projector /gcs/build-a-small-vlm-data/runs/e1_stage1/final/projector.pt --output_dir /gcs/build-a-small-vlm-data/runs/e3_seed1
SPOT=1 bash scripts/cloud/launch_vertex.sh run e0 stage2 -- python scripts/train.py --config configs/e0_text_only_lora.json --output_dir /gcs/build-a-small-vlm-data/runs/e0
SPOT=1 bash scripts/cloud/launch_vertex.sh run a1r4 stage2 -- python scripts/train.py --config configs/e3_stage2_lora.json --lora_rank 4 --lora_alpha 8 --init_projector /gcs/build-a-small-vlm-data/runs/e1_stage1/final/projector.pt --output_dir /gcs/build-a-small-vlm-data/runs/a1_rank4
SPOT=1 bash scripts/cloud/launch_vertex.sh run a2r64 stage2 -- python scripts/train.py --config configs/e3_stage2_lora.json --lora_rank 64 --lora_alpha 128 --init_projector /gcs/build-a-small-vlm-data/runs/e1_stage1/final/projector.pt --output_dir /gcs/build-a-small-vlm-data/runs/a2_rank64
```

- `--init_projector` is required: the configs point at a local path that does not exist on the cloud machine. E0 has no projector.
- **Ablation alpha (decided):** α = 2 × rank, passed explicitly with `--lora_alpha` (the config default is 32). See §3.
- Each output dir must be **new** (the trainer resumes from any checkpoint it finds there).
- Expected: setup ~9 min (staging COCO ~4.6 min), then 1,232 steps. E2 took 3.3–3.4 s/step; LoRA will be somewhat slower.

## 7. Monitoring and results

```bash
J=JOB_ID   # from the launch output or `bash scripts/cloud/launch_vertex.sh jobs`
gcloud ai custom-jobs describe projects/857796757601/locations/us-central1/customJobs/$J --project build-a-small-vlm --format="value(displayName,state,error.message)"
gcloud logging read "resource.type=\"ml_job\" AND resource.labels.job_id=\"$J\" AND textPayload:\"[entry\"" --project build-a-small-vlm --limit 20 --order=desc --format="value(textPayload)"
gcloud logging read "resource.type=\"ml_job\" AND resource.labels.job_id=\"$J\" AND jsonPayload.step:*" --project build-a-small-vlm --limit 3 --order=desc --format="table(jsonPayload.step,jsonPayload.loss,jsonPayload.grad_norm,jsonPayload.lr.projector,jsonPayload.lr.lora,jsonPayload.tokens_per_s,jsonPayload.peak_mem_gb)"
```

After the job ends: `gcloud storage cat gs://build-a-small-vlm-data/runs/NAME/final/summary.json` and the same last-100-steps mean:

```bash
gcloud storage cat gs://build-a-small-vlm-data/runs/NAME/train_log.jsonl | awk -F'"loss": ' '{split($2,a,","); split($0,s,"\"step\": "); split(s[2],b,","); if (b[1]>=1140 && b[1]<=1230) {n++; t+=a[1]; print b[1], a[1]}} END {printf "mean over %d lines = %.5f\n", n, t/n}'
```

## 8. Evaluation (not run yet)

```bash
# pilot first (64 questions per benchmark): checks that the datasets load and measures eval time
SPOT=1 bash scripts/cloud/launch_vertex.sh run eval_pilot none -- python scripts/evaluate.py --run_dir /gcs/build-a-small-vlm-data/runs/e2_seed0_lr1e-4 --name pilot_e2s0 --max_samples 64 --modes image --out_dir /gcs/build-a-small-vlm-data/eval_pilot
# full: E2/E3 in all three modes; E0 and zero-shot only no_image (the default for models without a projector)
SPOT=1 bash scripts/cloud/launch_vertex.sh run eval_e3s0 none -- python scripts/evaluate.py --run_dir /gcs/build-a-small-vlm-data/runs/e3_seed0 --name e3_seed0 --modes image gray no_image --out_dir /gcs/build-a-small-vlm-data/eval
SPOT=1 bash scripts/cloud/launch_vertex.sh run eval_zs none -- python scripts/evaluate.py --name zeroshot_text_only --out_dir /gcs/build-a-small-vlm-data/eval
# describe outputs for hand inspection: add --benchmarks describe
```

Re-running skips finished benchmarks (safe on Spot). The datasets come from the Hugging Face Hub and have never been downloaded by this code.

## 9. Gotchas we hit

- **Live training logs are in Cloud Logging as `jsonPayload`, not `textPayload`**, and `train_log.jsonl` appears in the bucket only when the job ends (the bucket mount uploads on close).
- **Spot preemption:** re-run the *exact same* command; it resumes from the last checkpoint (every 100 steps in Stage 2).
- Job IDs are long; a copy ending in `…00` may be rounded. Use the one from `launch_vertex.sh jobs`.
- Each launch uploads your current code: do not change files between launching runs that must match.
- Every job has ~9–12 min fixed overhead (machine, image pull, staging). Run each real training as one job.
- `est_cost_usd` in `summary.json` uses the on-demand rate and excludes overhead; real Spot cost is lower (see Billing).
- Git on Windows prints "LF will be replaced by CRLF" warnings: harmless.
- `requirements.txt` leaves `torch` unpinned; record package versions for the report.

## 10. Open items

1. ~~Ablation `lora_alpha` choice~~ (decided: α = 2 × rank, §3). 2. ~~E3 / E0 micro-batch~~ (done, §6.1). 3. Abstract updates: projector LR choice and how it was chosen,
1 epoch / 1,232 steps, cost table, credit wording (each project spends its own billing account's credit), role list, "own harness" wording.
4. Course dates (slides Dec 8, report Dec 18; unconfirmed). 5. Analysis script for H1–H3.
