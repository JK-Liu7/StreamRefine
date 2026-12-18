<div align="center">

# <picture><source media="(prefers-reduced-motion: reduce)" srcset="assets/icon.svg#still"><img src="assets/icon.svg" width="40" height="40" align="top" alt=""></picture> StreamRefine

## Learning When to Stop by Occasionally Continuing<br>in Medical Image Translation

<h3><img src="assets/iclr.svg" width="32" height="27" align="top" alt=""> ICLR 2027</h3>

<p>
  <img src="https://img.shields.io/badge/arXiv-B31B1B?style=for-the-badge&amp;logo=arxiv&amp;logoColor=white" alt="arXiv">
  <a href="https://streamrefine.github.io/"><img src="https://img.shields.io/badge/Project%20Page-Website-4F70C9?style=for-the-badge&amp;labelColor=555555" alt="Project page"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-8059BD?style=for-the-badge&amp;labelColor=555555" alt="Apache License 2.0"></a>
</p>

[Junkai&nbsp;Liu](https://junkailiu7.github.io/)<sup>1</sup>,&nbsp;[Xiyuan&nbsp;Wang](https://openreview.net/profile?id=~Xiyuan_Wang4)<sup>2</sup>,
[Anghong&nbsp;Du](https://scholar.google.com/citations?user=TMRAu_kAAAAJ)<sup>1</sup>,&nbsp;[Le&nbsp;Zhang](https://scholar.google.com/citations?hl=en&user=gpbEdHEAAAAJ)<sup>1</sup>

<sup>1</sup>School of Engineering, University&nbsp;of&nbsp;Birmingham<br>
<sup>2</sup>School of Biological Science and Medical&nbsp;Engineering, Southeast&nbsp;University

**StreamRefine** learns **when to stop** and **how to refine further** in 3D medical image translation.<br>
During training, Continue-to-Check occasionally runs extra steps to test whether stopping was premature.

</div>

<p align="center">
  <img src="assets/teaser.png" alt="StreamRefine occasionally continues past a proposed stop during training so later steps can improve and the model can learn when to stop." width="800">
</p>

## 🔎 Overview

Iterative medical image translation can benefit from multiple refinement steps, but different cases may require different amounts of computation. A fixed refinement horizon can therefore either stop too early or refine longer than necessary.

When a trajectory stops during training, later refinements receive no direct supervision. This also hides the evidence the model needs to learn whether stopping was the right decision.

StreamRefine addresses this by **occasionally continuing after a proposed stop**. These continued trajectories reveal whether additional refinement would still be useful and simultaneously provide supervision for otherwise skipped later refinements.

<p align="center">
  <img src="assets/framework.png" alt="StreamRefine framework" width="800">
</p>

## 💡 Key Ideas and Features

<table>
  <thead>
    <tr>
      <th align="left" width="34%">Component</th>
      <th align="left">How it works</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>🌊 <b>3D Stream Refinement</b></td>
      <td>Each step refines the full 3D latent volume using the source image and earlier predictions.</td>
    </tr>
    <tr>
      <td>📈 <b>Continue Benefit</b></td>
      <td>The training target weighs gains in translation quality against computational cost and anatomical changes estimated with a lightweight structural proxy.</td>
    </tr>
    <tr>
      <td>🔁 <b>Continue-to-Check</b></td>
      <td>During training, the model occasionally continues past a proposed stop. The extra steps train the refiner and show the stopping head whether continuing helped.</td>
    </tr>
    <tr>
      <td>⚖️ <b>Reach correction</b></td>
      <td>Training reweights the loss at each later step to account for the probability of reaching it.</td>
    </tr>
    <tr>
      <td>🧠 <b>Adaptive stopping</b></td>
      <td>At inference, the model uses the predicted Continue Benefit to decide when to stop for each case without access to the target volume.</td>
    </tr>
    <tr>
      <td>🪟 <b>Whole-volume inference</b></td>
      <td>All sliding windows advance together and share one stopping decision for the volume. KV caching lets the model reuse past computations.</td>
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

## 🔗 Citation
