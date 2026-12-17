# StreamRefine

**StreamRefine** is a Continue-to-Check framework for **adaptive iterative 3D medical image translation**.

Our core idea is to treat learned stopping as both a **computation decision** and a **learning decision**. If training stops whenever the model proposes stopping, later refinement states are no longer observed or directly supervised. StreamRefine therefore occasionally continues beyond proposed stops, allowing the same trajectories to teach both **when to stop** and **how to refine further**.

<p align="center">
  <img src="assets/teaser.png" alt="StreamRefine teaser" width="800">
</p>

StreamRefine combines four components.

- 🧊 **Distribution Matching Distillation (DMD)**, which transfers a task-specific non-autoregressive 3D flow teacher to a few-step refiner
- 🌊 **Stream Refinement**, which models translation as an autoregressive stream of successive 3D refinement states
- 📈 **Continue Benefit**, which estimates whether further refinement remains worthwhile
- 🔁 **Continue-to-Check**, which occasionally continues beyond proposed stops during training

By learning stopping and refinement together, StreamRefine improves the quality–efficiency trade-off while avoiding unnecessary refinement.

## 🔎 Overview

Iterative medical image translation can benefit from multiple refinement steps, but different cases may require different amounts of computation. A fixed refinement horizon can therefore either stop too early or refine longer than necessary.

When a trajectory stops during training, later refinements receive no direct supervision. This also hides the evidence the model needs to learn whether stopping was the right decision.

StreamRefine addresses this by **occasionally continuing after a proposed stop**. These continued trajectories reveal whether additional refinement would still be useful and simultaneously provide supervision for otherwise skipped later refinements.

<p align="center">
  <img src="assets/framework.png" alt="StreamRefine framework" width="800">
</p>

## 💡 Key Ideas

<table>
  <thead>
    <tr>
      <th align="left" width="34%">Component</th>
      <th align="left">Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>🧊 <b>Distribution Matching Distillation</b></td>
      <td>A frozen conditional 3D flow teacher and a learned score model compare the same noisy, self-generated volumes. Their difference guides the refiner.</td>
    </tr>
    <tr>
      <td>🌊 <b>3D Stream Refinement</b></td>
      <td>Represents translation as a sequence of complete 3D latent refinement states, where each new state is conditioned on the source and previous model predictions.</td>
    </tr>
    <tr>
      <td>📈 <b>Continue Benefit</b></td>
      <td>Measures whether future refinement remains worthwhile by balancing translation improvement, anatomy-related structural change, and computation cost.</td>
    </tr>
    <tr>
      <td>🔁 <b>Continue-to-Check</b></td>
      <td>Occasionally overrides proposed stops during training so that later outcomes can supervise both the stopping head and otherwise skipped refinements.</td>
    </tr>
  </tbody>
</table>

Together, these components let StreamRefine learn case-dependent stopping without giving up the opportunity to learn useful later refinements.

## ✨ Features

<table>
  <thead>
    <tr>
      <th align="left" width="34%">Feature</th>
      <th align="left">Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>🧠 <b>Adaptive stopping</b></td>
      <td>Predicts when further refinement is no longer worthwhile instead of using one fixed number of steps for every case.</td>
    </tr>
    <tr>
      <td>🫀 <b>Anatomy-aware decisions</b></td>
      <td>Uses a lightweight structural proxy when constructing the stopping target so that refinement quality is balanced against unnecessary anatomical change.</td>
    </tr>
    <tr>
      <td>🔁 <b>Later-refinement learning</b></td>
      <td>Continued trajectories directly train refinement states that naive stopping would otherwise skip.</td>
    </tr>
    <tr>
      <td>⚖️ <b>Reach correction</b></td>
      <td>Reweights losses for later states according to how often they are reached under stochastic continuation.</td>
    </tr>
    <tr>
      <td>🚫 <b>GT-free inference</b></td>
      <td>The stopping decision uses the predicted Continue Benefit. Neither the target volume nor the teacher is an input to the deployed refiner.</td>
    </tr>
    <tr>
      <td>🪟 <b>Whole-volume inference</b></td>
      <td>Supports synchronized sliding-window generation with shared volume-level stopping and KV caching.</td>
    </tr>
  </tbody>
</table>

## 📊 Experimental Scope

StreamRefine is evaluated on **10 translation tasks across 3 datasets**.

| Dataset | Ordered task IDs | DiT depth × width | Batch per GPU × accumulation |
| --- | --- | --- | --- |
| BraTS 2024 | `t2w_to_t2f`, `t1c_to_t1n`, `t2f_to_t2w`, `t1n_to_t2w`, `t1n_to_t1c` | 12 × 512 | 2 × 3 |
| SynthRAD 2025 | `mr_to_ct`, `cbct_to_ct`, `ct_to_mr` | 8 × 384 | 2 × 4 |
| AutoPET | `ct_to_pet`, `pet_to_ct` | 8 × 512 | 2 × 3 |

Each direction has its own teacher, refiner and checkpoints. `mr` denotes MRI, `t2f` denotes T2-FLAIR, and `t1c` denotes contrast-enhanced T1.

The experiments evaluate **translation quality**, **tumor/lesion ROI reconstruction**, **downstream segmentation**, and **computational efficiency**, together with mechanism analyses of later-refinement learning and stopping decisions.

## 🛠️ Usage

[Quick check](#installation-and-quick-check) · [Prepare data](#1-prepare-the-data) · [Pretrain a teacher](#2-pretrain-a-teacher) · [Train a refiner](#3-train-a-refiner-with-dmd) · [Run inference](#4-run-sliding-window-inference)

### Installation and quick check

Use Python 3.11 and install matching PyTorch and torchvision builds for your hardware. We tested PyTorch 2.7.1 with torchvision 0.22.1. Run the following commands in a Bash shell.

```bash
git clone https://github.com/JK-Liu7/StreamRefine.git
cd StreamRefine
python -m pip install -r requirements.txt
python ar/validate_streamrefine.py --manifest
python ar/train_teacher.py --list-tasks
python ar/tests/test_pipeline.py
```

The CPU test trains a tiny teacher on synthetic latents, runs DMD and checks sliding-window generation. It needs no medical data, pretrained weights or VidTok checkout. The validator checks all 10 teachers and 20 task–variant combinations. Run it without `--manifest` after editing local files.

### 1. Prepare the data

The example below translates **T2w → T2-FLAIR** on BraTS 2024. Run all commands from the repository root. The default training and caching presets use a CUDA device with BF16 support.

**Install the frozen tokenizer.** Clone [VidTok](https://github.com/microsoft/VidTok) at the tested revision.

```bash
git clone https://github.com/microsoft/VidTok.git external/VidTok
git -C external/VidTok checkout 6b18d25edbccbb5ca967750b489f69aa3616aa9d
mkdir -p checkpoints
```

Download the [non-causal KL-16 checkpoint](https://huggingface.co/microsoft/VidTok/blob/main/checkpoints/vidtok_kl_noncausal_488_16chn.ckpt) and save it as `checkpoints/vidtok_kl_noncausal_488_16chn.ckpt`. The matching YAML is in `external/VidTok/configs/`.

**Prepare a private JSON manifest.** Copy the template for your dataset and replace the example paths with your own. In the linked cache YAML, set `data.manifest` to the JSON file and `data.data_root` to the image directory. Relative YAML paths start at the repository root. Relative image paths start at `data.data_root`.

| Dataset ID | Manifest template | Cache configuration | Example task |
| --- | --- | --- | --- |
| `brats24` | [BraTS 2024](examples/brats24_input.json) | [BraTS YAML](ar/configs/cache/brats24_vidtok_kl16_mean.yaml) | `t2w_to_t2f` |
| `synthrad` | [SynthRAD 2025](examples/synthrad_input.json) | [SynthRAD YAML](ar/configs/cache/synthrad_vidtok_kl16_mean.yaml) | `mr_to_ct` |
| `autopet` | [AutoPET](examples/autopet_input.json) | [AutoPET YAML](ar/configs/cache/autopet_vidtok_kl16_mean.yaml) | `ct_to_pet` |

Each row represents one modality of one case. Use aligned volumes on the same voxel grid and give paired modalities the same `case_id` and `split`. Keep all visits of a participant in one split. Supply training and development data as `train` and `val`, and reserve separate subjects for final evaluation.

**Cache each dataset once.** The first command checks input paths. The second encodes the volumes and writes the caches.

```bash
python ar/tools/precompute_vidtok_kl_mean_latents.py --dataset brats24 --split all --dry-run
python ar/tools/precompute_vidtok_kl_mean_latents.py --dataset brats24 --split all \
  --batch-size 1 --num-workers 0 --no-continue-on-error
```

The cache directory `result/streamrefine_latents/brats24/` contains `pair_manifest_train.jsonl`, `pair_manifest_val.jsonl` and the per-modality caches. The first training run computes `latent_stats_train.json` from `cache_manifest_train.jsonl`. Both stages reuse those statistics. If only the forward records are available, the loader can reverse MRI → CT and CT → PET for the corresponding reverse tasks.

<details>
<summary>Using only a subset of modalities</summary>

Automatic statistics expect all training modalities for the dataset. If your SynthRAD training split contains only MRI and CT, compute the statistics explicitly before training.

```bash
python ar/tools/compute_latent_stats.py \
  --manifest result/streamrefine_latents/synthrad/cache_manifest_train.jsonl \
  --output result/streamrefine_latents/synthrad/latent_stats_train.json \
  --expected-modalities mr ct --allow-modality-subset
```

</details>

### 2. Pretrain a teacher

Train a separate non-autoregressive 3D diffusion teacher for each translation direction. The teacher predicts the rectified-flow velocity `y − ε` from the interpolated latent `(1 − t) ε + t y` and the source volume.

```bash
python ar/train_teacher.py --task t2w_to_t2f
```

The [teacher schedule](ar/configs/streamrefine/teacher.yaml) holds out 5% of training subjects for validation. For a small single-GPU trial with the default batch size, include at least three training subjects and one validation subject for the selected pair. Alternatively, pass `--val-manifest PATH` to use a separate, subject-disjoint validation pair manifest for the teacher.

The example writes checkpoints to `result/streamrefine_teacher/brats24/t2w_to_t2f/`.

| Checkpoint | Use |
| --- | --- |
| `teacher_best.pt` | Recommended DMD input, selected by validation velocity MSE |
| `teacher_last.pt` | Teacher weights after the final update |
| `latest.pt` | Full state for resuming teacher training |

Use `--task all` to train the ten teachers independently in sequence once all three datasets are cached. Add `--print-config` to preview a training command without opening the data.

### 3. Train a refiner with DMD

Choose **one** of the following commands. Both variants start from the same frozen task-specific teacher. StreamRefine can train directly from the teacher without a Fixed-K checkpoint.

**[StreamRefine](ar/configs/streamrefine/methods/streamrefine.yaml)** learns when to stop for each volume. It calibrates the latent MAE and PIR scales after paired warmup, then trains the stopping head for 1,000 updates before enabling adaptive decisions.

```bash
python ar/train_streamrefine.py --task t2w_to_t2f --variant streamrefine \
  --teacher-checkpoint result/streamrefine_teacher/brats24/t2w_to_t2f/teacher_best.pt \
  --output-dir result/runs/brats24_t2w_to_t2f_streamrefine
```

**[Fixed-K Refine](ar/configs/streamrefine/methods/fixed_k.yaml)** uses a fixed horizon of four refinements. This is the default if you omit `--variant`.

```bash
python ar/train_streamrefine.py --task t2w_to_t2f --variant fixed_k \
  --teacher-checkpoint result/streamrefine_teacher/brats24/t2w_to_t2f/teacher_best.pt \
  --output-dir result/runs/brats24_t2w_to_t2f_fixed_k
```

The [DMD schedule](ar/configs/streamrefine/dmd.yaml) starts with 10,000 paired warmup updates out of 100,000 total updates. Each refinement uses four Euler steps. DMD backpropagates through the final Euler step by default and updates the fake score model separately on detached samples.

- **Change tasks.** Use the same `--task` for both stages and update the teacher path and output directories. For example, `mr_to_ct` uses `result/streamrefine_teacher/synthrad/mr_to_ct/teacher_best.pt`. The [shared model presets](ar/configs/streamrefine/diffusion.yaml) select the architecture automatically. SynthRAD requires an eight-layer teacher for the eight-layer refiner.
- **Resume a run.** Repeat the original command to resume automatically, or pass `--resume PATH` with a full checkpoint such as `latest.pt`. Keep the same teacher file when resuming DMD. Use a new `--output-root` for independent teacher runs or `--output-dir` for independent refiner runs.

### 4. Run sliding-window inference

Use the refiner's `best.pt` or `last.pt`. The checkpoint supplies the task, model geometry, EMA setting and stopping policy. For Fixed-K Refine, change the run directory in the example to `brats24_t2w_to_t2f_fixed_k` and choose a separate prediction directory.

```bash
python ar/infer_sliding_window_streamrefine.py \
  --checkpoint result/runs/brats24_t2w_to_t2f_streamrefine/best.pt \
  --split val \
  --output-dir result/predictions/brats24_t2w_to_t2f_streamrefine
```

Generation and stopping use only the source volume and the trained refiner. This evaluation command also reads the paired target to compute metrics. Keep the local cache, training statistics and VidTok files available. Inference does not load the teacher.

The output directory contains `summary.json`, per-case metrics in `metrics.jsonl`, refinement records in `cases/<case_id>/trajectory.json` and middle-slice PNGs. Add `--max-cases 1` for a quick check or `--set metrics.lpips=false` to skip the LPIPS weight download. Load only trusted checkpoints.

## 📦 Repository scope

This release contains source code, portable configurations, example manifests and a synthetic CPU test. Medical data, trained weights, external tokenizer code and experiment outputs are excluded. Keep private manifests and generated logs outside version control. Preprocessing and model fingerprints bind each run to its inputs. Regenerate caches when changing the tokenizer or preprocessing.

The rollout and distribution-matching implementation adapt [Self-Forcing](https://arxiv.org/abs/2506.08009) to 3D latent volumes. See [dependency and attribution notes](THIRD_PARTY.md).
