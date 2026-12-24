<div align="center">

# <picture><source media="(prefers-reduced-motion: reduce)" srcset="assets/icon.svg#still"><img src="assets/icon.svg" width="40" height="40" align="top" alt=""></picture> StreamRefine

## Learning When to Stop by Occasionally Continuing<br>in Medical Image Translation

<h3><img src="assets/iclr.svg" width="32" height="27" align="top" alt=""> ICLR 2027</h3>

<p>
  <a href="https://arxiv.org/abs/2612.30016"><img src="https://img.shields.io/badge/arXiv-2612.30016-CE4369?style=for-the-badge&amp;labelColor=474C63&amp;logo=arxiv&amp;logoColor=white" alt="arXiv 2612.30016"></a>
  <a href="https://streamrefine.github.io/"><img src="https://img.shields.io/badge/Project%20Page-Website-3F68C7?style=for-the-badge&amp;labelColor=474C63" alt="Project page"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-7869B5?style=for-the-badge&amp;labelColor=474C63" alt="Apache License 2.0"></a>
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

## 📑 Table of Contents

- [🔎 Overview](#-overview)
- [💡 How StreamRefine Works](#-how-streamrefine-works)
- [📊 Experimental Scope](#-experimental-scope)
- [📂 Data](#-data)
- [🚀 Quick Start](#-quick-start)
- [📜 Licence](#-licence)
- [🙏 Acknowledgements](#-acknowledgements)
- [📮 Contact](#-contact)
- [🔗 Citation](#-citation)

## 🔎 Overview

**Would another step improve this scan?** If training always stops at step two, the model never learns what step three could do.

**Continue-to-Check** sometimes takes that extra step during training. In MRI-to-CT translation, StreamRefine compares both predictions with the real CT to learn whether continuing helped. At inference, it needs only the MRI and its own predictions to decide when to stop.

<p align="center">
  <img src="assets/framework.png" alt="StreamRefine framework" width="800">
</p>

## 💡 How StreamRefine Works

<table>
  <thead>
    <tr>
      <th align="left" width="34%">Component</th>
      <th align="left">Role</th>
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

We compare **8 methods** on **10 translation tasks** across **3 datasets**. The [interactive results](https://streamrefine.github.io/#results) show how image quality and computation vary by task.

- **Image quality.** We measure PSNR, SSIM and FID across all ten tasks.
- **Tumor detail.** On BraTS, we measure PSNR and SSIM inside tumors and use Dice scores to evaluate tumor segmentation.
- **Stopping and efficiency.** We count refinement steps and check whether continuing past the chosen stop would have improved the prediction.

## 📂 Data

Choose a dataset and download the scans for your task. A double arrow (↔) counts as two tasks, one in each direction.

| Dataset | Tasks | Resources |
| --- | --- | --- |
| [**BraTS 2024**](https://www.synapse.org/Synapse:syn53708249/wiki/626323) | T2w ↔ T2f, T1n ↔ T1c, T1n → T2w | [Download](https://www.synapse.org/Synapse:syn64952546) · [JSON](ar/configs/cache/examples/brats24_input.json) · [YAML](ar/configs/cache/brats24_vidtok_kl16_mean.yaml) |
| [**SynthRAD 2025**](https://synthrad2025.grand-challenge.org/synthrad2025/) | MRI ↔ CT, CBCT → CT | [Download](https://zenodo.org/records/15373853) · [JSON](ar/configs/cache/examples/synthrad_input.json) · [YAML](ar/configs/cache/synthrad_vidtok_kl16_mean.yaml) |
| [**AutoPET**](https://autopet.org/autopetiii.html#Database) | CT ↔ PET | [Download](https://doi.org/10.57754/FDAT.rdkqd-wdh87) · [JSON](ar/configs/cache/examples/autopet_input.json) · [YAML](ar/configs/cache/autopet_vidtok_kl16_mean.yaml) |

In BraTS, T1n and T1c are pre- and post-contrast T1 scans. T2w is T2-weighted MRI and T2f is T2-FLAIR.

1. **Create one JSON manifest per dataset.** Start from the linked JSON example. Give each modality its own entry. Aligned scans from the same case share a `case_id` and `split`. Keep each patient in either `train` or `val`.
2. **Set the paths in the matching YAML file.** Point `data.manifest` to the JSON file and `data.data_root` to the directory that contains the scans. Each `image_path` is relative to that directory.

<details>
<summary>Example manifest entries for a BraTS T2w → T2f pair</summary>

```json
[
  {
    "case_id": "gli_001",
    "split": "train",
    "modality": "t2w",
    "image_path": "gli_001/t2w.nii.gz",
    "cohort": "BraTS24-GLI"
  },
  {
    "case_id": "gli_001",
    "split": "train",
    "modality": "t2f",
    "image_path": "gli_001/t2f.nii.gz",
    "cohort": "BraTS24-GLI"
  }
]
```

</details>

## 🚀 Quick Start

### 1. Setup

Use Python 3.11 with compatible PyTorch and torchvision builds. Run all commands from the repository root.

```bash
python -m pip install -r requirements.txt
```

Place the [VidTok source](https://github.com/microsoft/VidTok/tree/6b18d25edbccbb5ca967750b489f69aa3616aa9d) in `external/VidTok/` and save the [KL-16 checkpoint](https://huggingface.co/microsoft/VidTok/blob/main/checkpoints/vidtok_kl_noncausal_488_16chn.ckpt) as `checkpoints/vidtok_kl_noncausal_488_16chn.ckpt`.

### 2. Cache the latent volumes

After [preparing the data](#-data), run this once per dataset. Set `--dataset` to `brats24`, `synthrad` or `autopet`.

```bash
python ar/tools/precompute_vidtok_kl_mean_latents.py --dataset brats24 --split all \
  --batch-size 1 --num-workers 0 --no-continue-on-error
```

### 3. Train StreamRefine

Run `python ar/train_teacher.py --list-tasks` to see all task IDs. For each task, train the teacher first and pass its checkpoint to StreamRefine. This example translates T2w to T2-FLAIR on BraTS 2024.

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

If our work helps your research, please consider giving this repository a star ⭐ or citing [StreamRefine](https://arxiv.org/abs/2612.30016).

```bibtex
@article{liu2026streamrefine,
  title={{StreamRefine}: Learning When to Stop by Occasionally Continuing in Medical Image Translation},
  author={Liu, Junkai and Wang, Xiyuan and Du, Anghong and Zhang, Le},
  journal={arXiv preprint arXiv:2612.30016},
  year={2026}
}
```
