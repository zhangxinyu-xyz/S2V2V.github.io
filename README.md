# S²V2V: Training-Free Video-to-Video with Sparse Points and Motion Guidance

<div align="center">
  <p><b>Accepted by BMVC 2025</b></p>

  <p>
    <a href="https://zhangxinyu-xyz.github.io/">Xinyu Zhang</a><sup>1</sup>,
    <a href="https://zichengduan.github.io/">Zicheng Duan</a><sup>2</sup>,
    <a href="https://donggong1.github.io/">Dong Gong</a><sup>3</sup>,
    <a href="https://lingqiao-adelaide.github.io/lingqiaoliu.github.io/">Lingqiao Liu</a><sup>2</sup>
  </p>

  <p>
    <sup>1</sup>The University of Auckland,
    <sup>2</sup>The University of Adelaide,
    <sup>3</sup>University of New South Wales
  </p>

  <p>
    <a href="https://zhangxinyu-xyz.github.io/S2V2V.github.io/"><img src="https://img.shields.io/badge/Project-Page-green"></a>
    <a href="https://bmvc2025.bmva.org/proceedings/257/"><img src="https://img.shields.io/badge/BMVC-2025-blue"></a>
    <a href="https://arxiv.org/abs/2501.07563"><img src="https://img.shields.io/badge/arXiv-2501.07563-b31b1b"></a>
  </p>
</div>

> S²V2V is a training-free paradigm for motion-controllable video-to-video generation with double sparse guidance.
> From a reference video it extracts (i) sparse point guidance, i.e. inter-frame motion correlation patterns at a few
> selected key points, and (ii) sparsity-based motion guidance, the same patterns refined in a local region around
> those points. A sparse motion consistency loss steers the denoising of a pre-trained video diffusion model towards
> the reference motion. It needs no training or fine-tuning and works with U-Net and DiT video diffusion models.

---

## 📖 Table of Contents

- [🔥 Update Log](#update-log)
- [🛠️ Method Overview](#method-overview)
- [🚀 Getting Started](#getting-started)
- [🏃 Running Scripts](#running-scripts)
- [📝 Notes](#notes)
- [🤝 Citation](#citation)
- [🙏 Acknowledgement](#acknowledgement)

---

<a id="update-log"></a>
## 🔥 Update Log

- **[2026/12]** Code (reference-based S²V2V on ZeroScope) and project page released.
- **[2025/07/31]** S²V2V is accepted by BMVC 2025.

---

<a id="method-overview"></a>
## 🛠️ Method Overview

Existing training-free motion-controllable methods operate on attention maps or on the noise estimate. They often
struggle to keep the generated video temporally coherent and to follow the guided motion accurately. S²V2V makes the
motion guidance explicit and sparse:

1. **Reference features.** The reference video is DDIM-inverted. Its temporal-attention features at an early
   inversion step give, for a point in an anchor frame, a correlation pattern with every later frame.
2. **Double sparse guidance.** The user clicks a few sparse points, one track with a point per anchor frame. The
   patterns of these points are refined in a local region around them.
3. **Sparse motion consistency loss.** During denoising, the same patterns are computed from the generated
   features. The gradient of their distance to the reference patterns is added to the noise estimate,
   steering the generation towards the reference motion.

<div align="center">
  <br>
  <img src="assets/framework.png" alt="S2V2V framework" width="95%">
  <br>
</div>

---

<a id="getting-started"></a>
## 🚀 Getting Started

### Clone this repo

```
git clone https://github.com/zhangxinyu-xyz/S2V2V.github.io.git S2V2V
```

The structure of the repo:
```text
S2V2V/
├── reference_based/            # motion from a reference video and clicked sparse points
│   ├── s2v2v/                  # S2V2V on ZeroScope (3D U-Net): inversion, motion guidance, guided DDIM, pipeline
│   ├── preprocess/             # point-picking GUI, reference inversion and features, reference motion guidance
│   ├── inference/              # guided generation
│   ├── third_party/diffusers/  # diffusers 0.31.0.dev0 as modified for S2V2V
│   ├── configs/                # one file per example
│   ├── data/                   # reference clips of the examples
│   └── run_s2v2v.sh            # all stages
├── assets/                     # figures of this README
├── pretrained/                 # checkpoints (see below)
├── requirements.txt
├── setup_env.sh
└── README.md
```

### Environment Setup

```bash
bash setup_env.sh        # conda env "s2v2v": python 3.10, torch 2.8 (CUDA 12.8), the pinned packages
conda activate s2v2v
```
`reference_based/s2v2v/` puts the bundled diffusers copy (`reference_based/third_party/diffusers/`) first on
`sys.path`, so diffusers needs no installation. `transformers` must be < 4.35 (see [Notes](#notes)).

### Checkpoints

```bash
huggingface-cli download cerspense/zeroscope_v2_576w --local-dir pretrained/zeroscope_v2_576w --exclude "zs2_576w/*"
```
`run_s2v2v.sh` reads it from `pretrained/` (set `MODEL=...` to use another folder).

### Data

The reference clips of the examples are in `reference_based/data/`: the UCF-Sports *Lifting* clip (16 frames,
384x384) and *drift-turn* of LOVEU-TGVE-2023 (DAVIS, [showlab/loveu-tgve-2023](https://github.com/showlab/loveu-tgve-2023)).

---

<a id="running-scripts"></a>
## 🏃 Running Scripts

### Reference-based: a reference video and sparse points (ZeroScope)

```bash
cd reference_based
bash run_s2v2v.sh configs/ucf_lifting.sh                   # "A panda is lifting weights in a garden."
bash run_s2v2v.sh configs/loveu_drift_turn.sh              # "A truck drifts on a muddy off-road track, sepia-toned."
BASELINE=1 bash run_s2v2v.sh configs/loveu_drift_turn.sh   # also generate without motion guidance
STAGES="3" bash run_s2v2v.sh configs/loveu_drift_turn.sh   # new prompt or seed: only stage 3 (stages 1-2 are cached)
```
A run takes about 2 minutes on an RTX 5090.

| stage | script | what it does |
|---|---|---|
| 1 | `preprocess/prepare_reference.py` | VAE-encodes and DDIM-inverts the clip (30 steps, z_T) and saves the temporal-transformer features at t'=1 |
| 2 | `preprocess/build_guidance.py` | sparse motion guidance M̂ of the clicked track on the mid and up blocks |
| 3 | `inference/generate.py` | from z_T (mixed with fresh noise by the noise prior), 30 DDIM steps with the gradient of the sparse motion consistency loss |

Outputs go to `reference_based/outputs/<name>/`: `cached_latents/`, `features_t1/`, `reference.gif`,
`guidance/sparse.pt` and `samples/<prompt>/<tag>.{gif,mp4,npy,json}` (the json has the arguments and the motion
loss of every step). The values of a case (sparse points, prompts, seed, noise prior, loss weight) are in its config.

**Your own reference video.**
```bash
cd reference_based
python preprocess/prepare_reference.py --model ../pretrained/zeroscope_v2_576w --video my.mp4 --work_dir outputs/my
python preprocess/pick_points.py --video outputs/my/reference.gif     # GUI: prints POINTS="[(x0, y0), ...]"
python preprocess/build_guidance.py --work_dir outputs/my --points "[(x0, y0), (x1, y1), ...]"
python inference/generate.py --model ../pretrained/zeroscope_v2_576w --work_dir outputs/my \
    --prompt "..." --seed 1234 --guidance outputs/my/guidance/sparse.pt
```
The points are on the latent grid (48x48 for 384x384; `x` = column, `y` = row), one per anchor frame 0..14 of the
16-frame clip. Several tracks: `--points "[[...track 1...], [...track 2...]]"`.

**Picking the points.** `preprocess/pick_points.py` needs a display and `pip install pygame imageio pillow numpy`,
but no GPU and no torch, so it runs on a laptop with the `reference.gif` written by stage 1. One window per anchor
frame: **left click** places the point, **right click / Backspace** removes it, **Enter / Space** goes to the next
frame, **Left arrow** goes back one frame, **G** shows the latent grid, **Esc** quits. Hollow circles show the
points of the previous frame. Pick a point that is visible in all frames and moves with the motion to transfer
(e.g. the end of the barbell). The script prints the `POINTS="..."` line for a config and saves `points.json`, the
clicked frames and `tracks.gif`. `--draw "$POINTS"` marks given tracks on any video.

---

<a id="notes"></a>
## 📝 Notes

* **transformers < 4.35.** Newer versions build the CLIP text encoder of ZeroScope without the default random
  initialisation, which shifts the random stream, so a given seed gives a different initial noise.
* **Run-to-run variation.** The backward pass of the guidance uses CUDA kernels with atomic adds, so two guided runs
  with the same seed can differ slightly after the first denoising step. `DETERMINISTIC=1 bash run_s2v2v.sh ...`
  makes repeated runs bit-identical in practice, at some speed cost.
* **Other GPUs and library versions** change the numerics, so results match the paper's figures in content but not
  bit for bit. The code was tested on an RTX 5090 and an A100 with torch 2.8.

---

<a id="citation"></a>
## 🤝 Citation

If you find this project useful, please cite:

```bibtex
@inproceedings{Zhang_2025_BMVC,
author    = {Xinyu Zhang and Zicheng Duan and Dong Gong and Lingqiao Liu},
title     = {S$^2$V2V: Training-Free Video-to-Video with Sparse Points and Motion Guidance},
booktitle = {36th British Machine Vision Conference 2025, {BMVC} 2025, Sheffield, UK, November 24-27, 2025},
publisher = {BMVA},
year      = {2025},
url       = {https://bmva-archive.org.uk/bmvc/2025/assets/papers/Paper_257/paper.pdf}
}
```

---

<a id="acknowledgement"></a>
## 🙏 Acknowledgement

This project builds upon [ZeroScope](https://huggingface.co/cerspense/zeroscope_v2_576w),
[MotionDirector](https://github.com/showlab/MotionDirector) and [diffusers](https://github.com/huggingface/diffusers).
`reference_based/third_party/diffusers/` keeps the Apache-2.0 license of diffusers (see the `LICENSE` file there).
We sincerely thank all contributors from the related communities.
