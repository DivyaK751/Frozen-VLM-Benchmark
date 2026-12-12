# E1 and E2: what was done and decided, and how to run E3, E0, the ablation and evaluation

*Last updated Dec 5, 2026, after the evaluation pilot and all POPE runs (§8). Written for teammates and for any AI assistant helping them.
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
| E3 seeds 0 and 1 | ✅ done (Dec 2, 4 × 32) | `runs/e3_seed0`, `runs/e3_seed1` |
| E0 (text-only control) | ✅ done (Dec 2, 8 × 16) | `runs/e0` |
| Ablation: LoRA rank 4 and 64 | ✅ done (Dec 2, α = 2 × rank, 4 × 32) | `runs/a1_rank4`, `runs/a2_rank64` |
| Evaluation pilot (E2 seed 0, 256 questions per benchmark) | ✅ done (Dec 4, §8.1) | `eval_pilot/pilot_e2s0/` |
| **POPE, all 8 models (18 model × mode runs)** | ✅ done (Dec 5, Vinod, §8.2–8.3) | `eval/<name>/<mode>/pope.jsonl`; analysis in `results/pope_analysis.*` |
| ScienceQA and TextVQA, all models | to do | `eval/<name>/<mode>/{scienceqa,textvqa}.jsonl` |
| Describe outputs (50 each, E2 and E3 seed 0) | to do | `eval/<name>/image/describe.jsonl` |
| **729-token variant** (E1 → E2 + E3, seed 0, §11) | in progress (Dec 7) | `runs/e1_stage1_729`, `runs/e2_729_seed0`, `runs/e3_729_seed0` |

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

## 8. Evaluation

Done: the pilot (§8.1), POPE for all models (§8.2–8.3, Vinod), ScienceQA and TextVQA for all models (§8.4, Ritwik). To do: the
describe outputs. Every full run must use commit **10c463a or later** (§8.1: ScienceQA token limit); check with `git log --oneline -1` before
launching. Re-running skips finished benchmarks (safe on Spot). Every model answers the same questions, so all comparisons are paired.

### 8.1 Pilot (Dec 4) and the one decision it led to

E2 seed 0, `image`, **256 questions per benchmark** (64 was too few: 4 batches, and the printed time rounds to 0.1 min). Job 344503183692791808,
output `eval_pilot/pilot_e2s0/image/`.

```bash
SPOT=1 bash scripts/cloud/launch_vertex.sh run eval_pilot none -- python scripts/evaluate.py --run_dir /gcs/build-a-small-vlm-data/runs/e2_seed0_lr1e-4 --name pilot_e2s0 --max_samples 256 --modes image --out_dir /gcs/build-a-small-vlm-data/eval_pilot
```

- All three Hub datasets load and parse. The image path works: E2 reads real text in TextVQA images ("Dakota Digital", "Gum Plus").
- **E2 answers in full sentences**, ignoring "Answer with the option's letter" / "single word or phrase": format failures ScienceQA 37%
  (e.g. "The capital of Nevada is Carson City."), POPE 35% ("There is a cup in the image."), TextVQA 13% (> 10 words; 157 of 256 answers
  are longer than 3 words, and a correct sentence scores 0 under VQA accuracy). E2's LLM is frozen, so the style must come from the
  visual prefix (inference, not tested).
- Time per 256 questions: ScienceQA ~0.3 min, TextVQA ~0.3 min, POPE ~0.2 min; download + load before each: ~68 s (incl. model load),
  ~83 s, < 10 s.
- **Decision (Dec 4): keep the lmms-eval prompts** (comparability with published numbers; the verbosity is itself a finding) and
  **raise ScienceQA `max_new_tokens` 16 → 32** (commit **10c463a**, `src/eval/tasks.py`). About 2% of ScienceQA answers were cut before
  naming an option. Decoding is greedy, so the first 16 tokens and the strict score are unchanged; 32 lets a later lenient re-scoring
  (matching the option text) see the answer. POPE (16) and TextVQA (32) unchanged. Scoring rules can change later without a GPU (raw
  outputs are saved); prompts and token limits cannot.

### 8.2 POPE runs (Dec 5, commit 10c463a)

One job per model, all launched in parallel. `G=/gcs/build-a-small-vlm-data`; E2 seed 1 shown, the others differ only in name, run dir and modes:

```bash
SPOT=1 bash scripts/cloud/launch_vertex.sh run pope_e2s1 none -- python scripts/evaluate.py --run_dir $G/runs/e2_seed1 --name e2_seed1 --benchmarks pope --modes image gray no_image --out_dir $G/eval
```

| Job name | `--name` | Modes | Job ID |
|---|---|---|---|
| pope_e2s0 | e2_seed0 (run dir `e2_seed0_lr1e-4`) | image, gray, no_image | 4945686667051663360 |
| pope_e2s1 | e2_seed1 | image, gray, no_image | 5613626786786050048 |
| pope_e3s0 | e3_seed0 | image, gray, no_image | 7180879457110982656 |
| pope_e3s1 | e3_seed1 | image, gray, no_image | 8307905263860449280 |
| pope_e0 | e0 | no_image | 354548321924153344 |
| pope_zs | zeroshot_text_only (no `--run_dir`) | no_image | 5700321079612932096 |
| pope_a1r4 | a1_rank4 | image, gray | 5961529858000420864 |
| pope_a2r64 | a2_rank64 | image, gray | 4778209055908823040 |

- `gray` was added for the two ablations (planned: `image` only); it costs ~6 min each and gives H3 two more points.
- Time per mode (9,000 questions): `image` ~5.6 min, `gray` ~5.5 min, `no_image` 1.2 min (E2, zero-shot) or 4.5–4.7 min (E3, E0: longer
  answers). E2 seed 0's job ran 13.6 min in all. Fixed cost inside an eval job is ~1 min (model load); waits for a Spot machine were
  2.5–12 min. So separate parallel jobs work well; chaining models into one job was not needed (and is untested).
- All POPE runs together: about 1.5 A100-hours.

### 8.3 POPE results

Reproduce on a laptop (no GPU, about a minute):

```bash
gcloud storage rsync -r gs://build-a-small-vlm-data/eval ../eval_local
python scripts/analyze_pope.py --eval_dir ../eval_local > ../pope_analysis.txt
```

Its full output is committed as `results/pope_analysis.txt` and `results/pope_analysis.json`. Two scorings of the same saved answers:
**strict** (the main score, abstract §7: the answer must begin with yes/no, anything else is a format failure and counts as wrong) and
**lenient** (LLaVA's `eval_pope.py` rule: first sentence; "no"/"not" → no, else yes; so "There is a cup in the image." = yes). Only E2 has
format failures; for every other model the two scorings are identical. CIs: 95% bootstrap over the 9,000 items, 1,000 resamples, mean
over seeds, paired comparisons.

All of POPE, `image` mode (text-only models: `no_image`). POPE is exactly half yes, so **always answering yes gives accuracy 0.500,
F1 0.667**.

| Model | Lenient accuracy [95% CI] | Lenient F1 | Yes-rate | Strict accuracy |
|---|---|---|---|---|
| **Rank 64** | **0.574** [0.564, 0.584] | 0.699 | 91.7% | 0.574 |
| Rank 4 | 0.518 [0.508, 0.529] | 0.675 | 98.2% | 0.518 |
| E2 (2 seeds) | 0.516 [0.507, 0.526] | 0.672 | 97.6% | 0.305 (36–38% format failures) |
| E3 (2 seeds) | 0.501 [0.492, 0.512] | 0.667 | 99.9% | 0.501 |
| E0 | 0.500 [0.490, 0.510] | 0.667 | 100% | 0.500 |
| Zero-shot | 0.498 [0.487, 0.508] | 0.660 | 97.6% | 0.498 |

1. **Sanity check passed:** E2 `no_image` equals zero-shot Qwen to every digit (0.4977 / 0.6596 / 0.9757, both seeds), as it must: the
   projector is unused there and the LLM is frozen.
2. **Every model is near "always yes".** Only rank 64 is clearly above the floor. This matches reports for the original LLaVA on POPE
   (yes in 95–99% of answers, accuracy about 50–54%).
3. **H2 (E2 hallucinates more than E3) is not supported.** E3 − E2: strict F1 +0.218, accuracy +0.197, yes-rate +0.393; lenient F1
   −0.005 [−0.007, −0.003], accuracy −0.015, yes-rate +0.023 [0.020, 0.026]; adversarial F1 −0.002 (n.s.). The strict gap is answer
   format; once format is set aside, E3 says yes slightly *more*. H1's POPE piece is the same story (strict +0.197, lenient −0.015).
4. **The image reaches the models; the yes-habit wins.** With the real image a "no" is right 83% of the time (E2), 95% (rank 64,
   744 "no"s) or 100% (E3 seed 0: 25, rank 4: 160); E2 without the image: 36–45%. With `gray`, E3 and the ablations never say no.
5. **Rank 64** shows the classic POPE ordering, random 0.604 > popular 0.572 > adversarial 0.546; hallucination rate by category 63%
   (animal) to 100% (kitchen). No clean rank trend (rank 4 0.518, rank 16 = E3 0.501, rank 64 0.574); one seed each.
6. **H3, POPE part: blanking barely matters.** Lenient S_img − S_gray: E3 +0.001, rank 4 +0.018, E2 +0.029, rank 64 +0.074. The
   relative drop prints exactly 1.000 for E3 and the ablations because S_gray = 0.500 = chance (x / x); for E3 its CI is [0.11, 4.9].
   **Report the absolute drop for POPE.** Image models − E0 (lenient accuracy): E2 +0.016, E3 +0.001, rank 4 +0.018, rank 64 +0.074.

### 8.4 ScienceQA and TextVQA runs (Dec 5, commit 10c463a, Ritwik)

One job per model, `--benchmarks scienceqa textvqa`, same `$G/eval` output folders as POPE (POPE files were backed up first to
`eval_backup_pope/`). Six jobs ran three at a time (project GPU limit), about 40 min in all; the two ablations ran after.

| Job name | `--name` | Modes | Job ID |
|---|---|---|---|
| eval_e2s0 | e2_seed0 (run dir `e2_seed0_lr1e-4`) | image, gray, no_image | 4274030198015393792 |
| eval_e2s1 | e2_seed1 | image, gray, no_image | 9142210288970366976 |
| eval_e3s0 | e3_seed0 | image, gray, no_image | 3652533449438265344 |
| eval_e3s1 | e3_seed1 | image, gray, no_image | 4028584018323701760 |
| eval_e0 | e0 | no_image | 1056208264259174400 |
| eval_zs | zeroshot_text_only (no `--run_dir`) | no_image | 3339533275336015872 |
| eval_a1 | a1_rank4 | image, gray | 4132448284729933824 |
| eval_a2 | a2_rank64 | image, gray | 8719364505206784000 |

Checks: E2 `no_image` equals zero-shot on both benchmarks (50.4% ScienceQA, 4.9% TextVQA, as on POPE); `load_eval_model` loads each
run's own `final/projector.pt`. Raw outputs show the same style effect as POPE: E3 answers TextVQA in sentences that contain the
right text ("This is a self-righteous beer.") but score 0 under VQA accuracy.

**One lenient method for all three benchmarks.** The rules now live in `src/eval/lenient.py`, and both analysis scripts import
them: POPE = LLaVA's `eval_pope.py` rule (unchanged, moved from `analyze_pope.py`; `results/pope_analysis.*` are unaffected);
ScienceQA = strict letter, else the option text (choices joined back by `idx`, cached in `<eval_dir>/scienceqa_choices.json`);
TextVQA = official VQA accuracy with the same normaliser, a human answer also matching when it appears inside the output. The
earlier `rescore_relaxed.py` (branch `eval-summary`) used its own rules and is superseded; do not quote its numbers.

Reproduce on a laptop (no GPU; the first run downloads ScienceQA once for the option texts):

```bash
gcloud storage rsync -r gs://build-a-small-vlm-data/eval ../eval_local
python scripts/analyze_sqa_textvqa.py --eval_dir ../eval_local > results/sqa_textvqa_analysis.txt
cp ../eval_local/sqa_textvqa_analysis.json results/
```

It reports, with 95% bootstrap CIs (same `src/eval/stats.py` as POPE): every run strict vs lenient; models per benchmark; H1 as
E3 − E2 per benchmark plus the "largest gain on ScienceQA" test (difference of gains); H3 as S_img − S_gray and the relative drop
per benchmark, the TextVQA/POPE drop minus the ScienceQA drop, and E3's drop minus E2's; image models minus E0 and zero-shot; the
rank ablation. Results: `results/sqa_textvqa_analysis.txt` and `.json`.

#### 8.4.1 ScienceQA and TextVQA results

Full output: `results/sqa_textvqa_analysis.txt` / `.json` (18 runs; 2,017 ScienceQA, 5,000 TextVQA, 9,000 POPE questions per run).
Means over seeds with 95% bootstrap CIs; comparisons paired. Main mode `image` (text-only models: `no_image`).

| Model | ScienceQA strict | ScienceQA lenient | TextVQA strict | TextVQA lenient |
|---|---|---|---|---|
| Zero-shot | **0.504** [0.481, 0.526] | 0.511 [0.489, 0.532] | 0.049 [0.043, 0.055] | 0.053 [0.047, 0.059] |
| E0 | 0.421 [0.400, 0.444] | 0.463 [0.441, 0.485] | 0.012 [0.009, 0.015] | 0.076 [0.069, 0.083] |
| E2 (2 seeds) | 0.341 [0.320, 0.360] | **0.532** [0.510, 0.553] | **0.068** [0.061, 0.075] | 0.181 [0.171, 0.192] |
| E3 (2 seeds) | 0.276 [0.258, 0.294] | 0.502 [0.481, 0.522] | 0.016 [0.013, 0.020] | 0.289 [0.278, 0.300] |
| Rank 4 | 0.293 [0.273, 0.312] | 0.522 [0.500, 0.542] | 0.046 [0.041, 0.052] | 0.268 [0.255, 0.279] |
| Rank 64 | 0.212 [0.194, 0.230] | 0.466 [0.442, 0.486] | 0.010 [0.007, 0.013] | **0.296** [0.285, 0.308] |

1. **Sanity check passed:** E2 `no_image` gives the same outputs as zero-shot, question by question, on both benchmarks.
2. **Strict scores are dominated by answer format** (ScienceQA format failures: E2 35–37%, E3 43–47%, rank 64 55%; zero-shot 10%).
   Matching the option text lifts E2 from 0.341 to 0.532 and E3 from 0.276 to 0.502.
3. **H1 is supported only for TextVQA, lenient.** E3 − E2: TextVQA lenient **+0.108** [0.097, 0.118]; strict −0.052. ScienceQA:
   strict −0.064, lenient −0.030 [−0.051, −0.008]; POPE: strict +0.197, lenient −0.015 (§8.3). **"Largest gain on ScienceQA" is
   not supported:** lenient (ScienceQA gain − TextVQA gain) = −0.138 [−0.160, −0.115].
4. **The image is used, mostly for reading.** Lenient TextVQA, image − gray: E2 +0.117, E3 +0.208, rank 4 +0.188, rank 64 +0.215
   (all significant); image models − E0: +0.105 to +0.220. ScienceQA lenient, image − gray: E2 +0.060, E3 +0.025, rank 4 +0.037,
   rank 64 +0.008 (n.s.). On ScienceQA no image model beats zero-shot Qwen (lenient differences n.s., rank 64 −0.045).
5. **H3 part 1 (drop larger on TextVQA/POPE than on ScienceQA): supported for TextVQA, not for POPE.** Lenient TextVQA drop −
   ScienceQA drop: E2 +0.056, E3 +0.183, rank 4 +0.151, rank 64 +0.206 (all significant). POPE − ScienceQA: E2 −0.031, E3 −0.024
   (POPE is saturated by the yes-habit, §8.3); rank 64 +0.066.
6. **H3 part 2 (E2 leans more on language priors: smaller drop than E3): mixed.** Lenient E3 drop − E2 drop: TextVQA **+0.092**
   [0.080, 0.101] (as predicted); ScienceQA −0.035 and POPE −0.028 (reversed).
7. **Rank:** reading improves slightly with rank (TextVQA lenient 0.268 → 0.289 → 0.296), the multiple-choice score falls
   (ScienceQA lenient 0.522 → 0.502 → 0.466; strict 0.293 → 0.276 → 0.212). One seed for ranks 4 and 64.
8. The chance-normalised relative drop is undefined for strict ScienceQA (most image models score below chance, 0.35); report the
   absolute drop there, as for POPE.

## 9. Gotchas we hit

- **Live training logs are in Cloud Logging as `jsonPayload`, not `textPayload`**, and `train_log.jsonl` appears in the bucket only when the job ends (the bucket mount uploads on close).
- **Spot preemption:** re-run the *exact same* command; it resumes from the last checkpoint (every 100 steps in Stage 2).
- Job IDs are long; a copy ending in `…00` may be rounded. Use the one from `launch_vertex.sh jobs`.
- Each launch uploads your current code: do not change files between launching runs that must match.
- Every job has ~9–12 min fixed overhead (machine, image pull, staging). Run each real training as one job.
- `est_cost_usd` in `summary.json` uses the on-demand rate and excludes overhead; real Spot cost is lower (see Billing).
- Git on Windows prints "LF will be replaced by CRLF" warnings: harmless.
- `requirements.txt` leaves `torch` unpinned; record package versions for the report.
- **Evaluation jobs are cheap to start:** ~1 min inside the job (model load); the rest of the "overhead" is waiting for a Spot machine.
- **Two jobs writing the same `<name>/<mode>/metrics.json` at the same moment can drop one benchmark's entry** (POPE and ScienceQA for
  the same model, say). The per-question `.jsonl` files are separate and safe, and the stats read those; `metrics.json` is a convenience.
- **E2's strict scores are dominated by answer format** (sentences instead of yes/no or a letter). Always show lenient scores (or
  accuracy on parsed answers) beside strict when comparing E2 with anything, as §8.3 does.
- **The relative blank-image drop breaks down near chance:** undefined when S_img ≤ chance, and exactly 1 whenever S_gray = chance.
- `gcloud storage cp` of `eval/*/*/pope.jsonl` into one folder overwrites files (all have the same name); use `gcloud storage rsync -r`.

## 10. Open items

1. ~~Ablation `lora_alpha` choice~~ (decided: α = 2 × rank, §3). 2. ~~E3 / E0 micro-batch~~ (done, §6.1). 3. Abstract updates: projector LR choice and how it was chosen,
1 epoch / 1,232 steps, cost table, credit wording (each project spends its own billing account's credit), role list, "own harness" wording.
4. Course dates (slides Dec 8, report Dec 18; unconfirmed). 5. ~~Analysis for H1–H3~~ (POPE: §8.3; ScienceQA, TextVQA and the cross-benchmark parts: §8.4). 6. ~~Lenient ScienceQA
re-scoring~~ (`src/eval/lenient.py`, §8.4). 7. Describe outputs (50 each, E2 and E3 seed 0).
8. Wording for H2 in the report: "not supported" (lenient gap tiny and slightly reversed) or "reversed".

## 11. 729-token variant (no pooling), Dec 7–8

Stretch goal from abstract §6: the same E1 → E2 / E3 pipeline with **all 729 SigLIP patches** as visual tokens (`pool_grid` 27) instead of
169. One seed, `image` mode only, for the slides. Budget check: about $200 of credit left; this needs roughly 18 A100-hours (≈ $80
on-demand, less on Spot), under the abstract's "$100 must remain" rule.

**What changed in the code:** the image-token count now follows the run's `pool_grid` everywhere. `format_example(...,
num_image_tokens=...)`, `get_dataloader(..., num_image_tokens=...)`, and `train.py` passes `cfg.pool_grid ** 2`. Evaluation reads
`pool_grid` from the run's saved `final/config.json` (`run_pool_grid`), so a 729 model is always evaluated with 729-token prompts, and
`evaluate.py` prints the count it uses. 169-token runs are unchanged. Tests: `tests/test_tokens_729.py`.

**Configs** (differ from the 169 versions only in `pool_grid`, micro-batch and `grad_accum`; the effective batch is the same, which
the test checks): `configs/e1_stage1_729.json` (8 × 32), `e2_stage2_projector_729.json` (2 × 64), `e3_stage2_lora_729.json` (2 × 64).
Sequences: Stage 1 max 828 tokens, Stage 2 max 1,684 (169-token runs: 268 / 1,124), still under `MAX_LEN` 2048, so nothing is cut.

**Order:** E1-729 must finish before E2-729 and E3-729, which then run **at the same time**. Estimated (not measured): E1-729 ~5–7 h,
E2-729 ~3 h, E3-729 ~6–8 h, eval ~1–2 h. Output folders are new; do not reuse any 169-token folder.

```bash
G=/gcs/build-a-small-vlm-data
# 1. Now: Stage 1 at 729 tokens (critical path). Micro-batch 8 holds ~6.2K tokens, fewer than the 169-token E1's 7K (peak 29.9 GB).
SPOT=1 bash scripts/cloud/launch_vertex.sh run e1_729 stage1 -- python scripts/train.py --config configs/e1_stage1_729.json --output_dir $G/runs/e1_stage1_729

# 2. Same time: memory/speed tests for Stage 2 at micro-batch 4 (2 is the safe default in the configs).
#    They borrow the 169-token E1 projector: same shapes, and only memory and speed are measured.
SPOT=1 DISK_GB=100 bash scripts/cloud/launch_vertex.sh run tune729_e2_mb4 pilot -- python scripts/train.py --config configs/e2_stage2_projector_729.json --split pilot --micro_batch_size 4 --grad_accum 1 --max_steps 30 --init_projector $G/runs/e1_stage1/final/projector.pt --output_dir $G/runs/tune729_e2_mb4
SPOT=1 DISK_GB=100 bash scripts/cloud/launch_vertex.sh run tune729_e3_mb4 pilot -- python scripts/train.py --config configs/e3_stage2_lora_729.json --split pilot --micro_batch_size 4 --grad_accum 1 --max_steps 30 --init_projector $G/runs/e1_stage1/final/projector.pt --output_dir $G/runs/tune729_e3_mb4
```

Read `peak_mem_gb` from each tune run (§7). Worst case on the full data ≈ 2 + (pilot peak − 2) × 1.17 (1.17 = 1688 / 1448, the longest
padded sequences at 729 tokens). If that is under ~37 GB, use micro-batch 4 for the full run (`--micro_batch_size 4 --grad_accum 32`,
faster); otherwise keep the configs' 2 × 64. Full-run time ≈ tune s/step × `grad_accum` × 1,232 steps.

```bash
# 3. After E1-729 has finished (runs/e1_stage1_729/final/projector.pt exists): E2-729 and E3-729 together.
SPOT=1 bash scripts/cloud/launch_vertex.sh run e2_729 stage2 -- python scripts/train.py --config configs/e2_stage2_projector_729.json --init_projector $G/runs/e1_stage1_729/final/projector.pt --output_dir $G/runs/e2_729_seed0
SPOT=1 bash scripts/cloud/launch_vertex.sh run e3_729 stage2 -- python scripts/train.py --config configs/e3_stage2_lora_729.json --init_projector $G/runs/e1_stage1_729/final/projector.pt --output_dir $G/runs/e3_729_seed0
#    (add --micro_batch_size 4 --grad_accum 32 to a line if its tune run passed)

# 4. After each finishes: all three benchmarks in ONE job per model (two jobs on one model can clash on metrics.json, §9).
SPOT=1 bash scripts/cloud/launch_vertex.sh run eval_e2_729 none -- python scripts/evaluate.py --run_dir $G/runs/e2_729_seed0 --name e2_729_seed0 --benchmarks scienceqa textvqa pope --modes image --out_dir $G/eval
SPOT=1 bash scripts/cloud/launch_vertex.sh run eval_e3_729 none -- python scripts/evaluate.py --run_dir $G/runs/e3_729_seed0 --name e3_729_seed0 --benchmarks scienceqa textvqa pope --modes image --out_dir $G/eval
```

Check the eval log's first line says `729 visual tokens`. Compare against E2 / E3 **seed 0** at 169 tokens, and label the slide as one
seed, `image` mode only. On Spot preemption, re-run the identical command (it resumes); keep the repo unchanged between launches.

### 11.1 What happened (Dec 8)

Both tune runs passed at micro-batch 4 (pilot peak 20.29 GB for E2, 27.43 GB for E3 → worst case ≈ 23.4 / 31.7 GB), so E2-729 and
E3-729 ran at **4 × 32** (effective batch 128, same as the 169-token runs).

| Run | Final step loss | Training time | Peak memory | Notes |
|---|---|---|---|---|
| E1-729 | 2.74 (169: 2.96) | 5.5 h wall (02:39–08:11 UTC) | 23.5 GB | Spot preempted twice (resumed from steps 400 and 600); ~25K tokens/s |
| E2-729 | 1.67 (169 seed 0: 1.70) | 2.08 h | 24.03 GB | no preemption |
| E3-729 | 1.48 (169 seed 0: 1.49) | 3.48 h | 32.56 GB | no preemption |

Eval took ~15 min per model (`eval_e2_729`, `eval_e3_729`; outputs in `$G/eval/e{2,3}_729_seed0/image/`, metrics copied to
`results/eval_metrics/`).

### 11.2 Results: 169 vs 729 tokens (seed 0, `image` mode, full test sets)

Accuracy, with the share of unparseable answers (format failures, scored wrong) in brackets.

| Model | Tokens | ScienceQA | TextVQA | POPE acc | POPE F1 | POPE yes-rate |
|---|---|---|---|---|---|---|
| E2 | 169 | 34.4% (35%) | 6.8% (12%) | 31.2% (36%) | 0.458 | 0.62 |
| E2 | **729** | **55.9%** (0%) | **16.2%** (3%) | 25.5% (43%) | 0.388 | 0.55 |
| E3 | 169 | 27.5% (47%) | 1.3% (17%) | 50.3% (0%) | 0.668 | 1.00 |
| E3 | **729** | 29.9% (39%) | 5.9% (14%) | 54.1% (0%) | 0.684 | 0.95 |

- **ScienceQA / TextVQA: 729 tokens helps both, E2 by far the most** (+21.5 and +9.4 points). Much of E2's ScienceQA gain is format:
  failures fall from 35% to 0%, so nearly every answer becomes a scoreable letter. At 169 tokens, matching the option text already lifts
  E2 to 0.532 (§8.4.1), close to E2-729's strict 0.559, so the ScienceQA gain is mostly format, not better image understanding.
  E3 gains little and still fails the format often.
- **POPE: no hallucination gain.** E3 still answers "yes" to 95% of questions, so its 54% is near chance. E2-729 gets *worse*: 43% of its
  answers are a sentence ("There is a person in the image.") or a noun ("Snowboarding") instead of yes/no; on the answers that are yes/no
  its accuracy is 44.5% (F1 0.60), still at chance.
- Training loss barely moves with 4.3× the tokens (E2 1.70 → 1.67, E3 1.49 → 1.48); the eval differences come mostly from answer format.
- **Caveat:** one seed per configuration. For scale, the two 169-token E2 seeds differ by under 1 point on ScienceQA (mean 0.341, seed 0 0.344).

Figure for the slide: `results/figures/tokens_169_vs_729.png` (`python scripts/plot_tokens.py`).
