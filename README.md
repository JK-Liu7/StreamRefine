# <picture><source media="(prefers-reduced-motion: reduce)" srcset="assets/icon.svg#still"><img src="assets/icon.svg" width="40" height="40" align="top" alt=""></picture> StreamRefine

**StreamRefine** is a Continue-to-Check framework for **adaptive iterative 3D medical image translation**.

Our core idea is to treat learned stopping as both a **computation decision** and a **learning decision**. If training stops whenever the model proposes stopping, later refinement states are no longer observed or directly supervised. StreamRefine therefore occasionally continues beyond proposed stops, allowing the same trajectories to teach both **when to stop** and **how to refine further**.

<p align="center">
  <img src="assets/teaser.png" alt="StreamRefine teaser" width="800">
</p>

StreamRefine combines three key components.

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
      <td>The refiner uses its predicted Continue Benefit to decide when to stop without access to the target volume.</td>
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

`mr` denotes MRI, `t2f` denotes T2-FLAIR, and `t1c` denotes contrast-enhanced T1.

The experiments evaluate **translation quality**, **tumor/lesion ROI reconstruction**, **downstream segmentation**, and **computational efficiency**, together with mechanism analyses of later-refinement learning and stopping decisions.

## 🛠️ Usage

### 1. Setup

Use Python 3.11 with matching PyTorch and torchvision builds. Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
git clone https://github.com/microsoft/VidTok.git external/VidTok
git -C external/VidTok checkout 6b18d25edbccbb5ca967750b489f69aa3616aa9d
```

Save the [VidTok KL-16 checkpoint](https://huggingface.co/microsoft/VidTok/blob/main/checkpoints/vidtok_kl_noncausal_488_16chn.ckpt) as `checkpoints/vidtok_kl_noncausal_488_16chn.ckpt`.

### 2. Prepare the data

Create a JSON manifest from the [examples](ar/configs/cache/examples/). Give aligned modalities the same `case_id` and keep subjects separate across `train` and `val`. Set `data.manifest` and `data.data_root` in the [cache configuration](ar/configs/cache/) for your dataset.

Cache each dataset once. Use `brats24`, `synthrad` or `autopet`.

```bash
python ar/tools/precompute_vidtok_kl_mean_latents.py --dataset brats24 --split all \
  --batch-size 1 --num-workers 0 --no-continue-on-error
```

### 3. Train StreamRefine

For each translation task, train the teacher first and pass its checkpoint to StreamRefine. This example translates T2w to T2-FLAIR on BraTS 2024.

```bash
python ar/train_teacher.py --task t2w_to_t2f

python ar/train_streamrefine.py --task t2w_to_t2f --variant streamrefine \
  --teacher-checkpoint result/streamrefine_teacher/brats24/t2w_to_t2f/teacher_best.pt \
  --output-dir result/runs/brats24_t2w_to_t2f_streamrefine
```

### 4. Inference

```bash
python ar/infer_sliding_window_streamrefine.py \
  --checkpoint result/runs/brats24_t2w_to_t2f_streamrefine/best.pt \
  --split val --output-dir result/predictions/brats24_t2w_to_t2f
```

The refiner generates from the source volume alone. Evaluation uses the paired target and writes `summary.json`, `metrics.jsonl` and preview images.

## 📜 Licence

We release the StreamRefine source code under the [Apache License 2.0](LICENSE). Third-party components retain their original licences.

## 🙏 Acknowledgements

We thank the [MONAI](https://github.com/Project-MONAI/MONAI) and [VidTok](https://github.com/microsoft/VidTok) teams for the tools we use to preprocess and encode 3D medical images. We also thank the authors of [CausVid](https://github.com/tianweiy/CausVid) and [Self Forcing](https://github.com/guandeh17/Self-Forcing) for sharing their training code.

## 📮 Contact

For implementation questions or bug reports, please [open an issue](https://github.com/JK-Liu7/StreamRefine/issues). For feedback or research collaborations, contact Junkai Liu at [jxl1920@student.bham.ac.uk](mailto:jxl1920@student.bham.ac.uk) or [liujk1997@gmail.com](mailto:liujk1997@gmail.com).
