<div align="center">

<img src="assets/wordmark.svg" alt="CleanMDM" width="360" />

<h2>Clean Motion Diffusion Model for Multimodal Motion Cleanup</h2>

<p>
  <a href="https://github.com/LZVSDY">Zhe Li</a><sup>1,*</sup> &nbsp;&nbsp;
  Shicheng Wang<sup>2,*</sup> &nbsp;&nbsp;
  Bowen Cai<sup>3</sup> &nbsp;&nbsp;
  Huan Fu<sup>3,†</sup>
</p>

<p>
  <sup>1</sup> Peking University &nbsp;&nbsp; <sup>2</sup> Light Origins &nbsp;&nbsp; <sup>3</sup> Alibaba<br />
  <sub><sup>*</sup> Equal contribution &nbsp;&nbsp; <sup>†</sup> Corresponding author</sub>
</p>

[![Home Page](https://img.shields.io/badge/Home_Page-1769AA?style=for-the-badge&logo=github&logoColor=white)](https://github.com/LZVSDY/CleanMDM-Page)
[![arXiv](https://img.shields.io/badge/arXiv-2610.05411-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2610.05411)
[![Demo video](https://img.shields.io/badge/Demo_video-5m_14s-087E82?style=for-the-badge)](assets/demo.mp4)
[![Model architecture](https://img.shields.io/badge/Architecture-25445C?style=for-the-badge&logo=pytorch&logoColor=white)](#method)

**Clean up a noisy motion clip, fill a gap, or direct a movement with keyframes and text.**

</div>

<p align="center">
  <a href="assets/demo.mp4"><img src="assets/kick.webp" width="100%" alt="CleanMDM and GenMo perform a side kick. The reference skeleton shows the desired leg position." /></a>
  <br />
  <sub><b>Multimodal cleanup</b> · Watch how closely the kicking leg follows the 2D keyframes.</sub>
</p>

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/auto.webp" width="100%" alt="CleanMDM and StableMotion repair a noisy high step." /><br />
      <b>Automatic cleanup</b><br />
      <sub>Watch the raised hand and the supporting foot.</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/crawl.webp" width="100%" alt="CleanMDM and CondMDI fill the gap between standing and crawling." /><br />
      <b>Inbetweening</b><br />
      <sub>Follow the hands as they meet the ground.</sub>
    </td>
  </tr>
</table>

<p align="center">
  <a href="assets/demo.mp4"><b>Watch the full demo</b></a> &nbsp; · &nbsp; 5 min 14 s &nbsp; · &nbsp; MP4 &nbsp; · &nbsp; 8.5 MB
</p>

## From a rough draft to clean motion

CleanMDM uses the reliable parts of a 3D motion clip to guide the repair. Mark a damaged interval, add a few poses, or describe the movement in words. The same model also works with the draft alone.

<p align="center">
  <img src="assets/teaser.png" width="92%" alt="A motion sequence with a missing interval, the sketch and 3D poses used as guidance, and the completed sequence." /><br />
  <sub>Top to bottom · Original draft, optional guidance, and the repaired motion.</sub>
</p>

## Method

A [flow-matching Transformer](https://arxiv.org/pdf/2610.05411) reconstructs the motion in latent space. During training, a discriminator scores whole sequences to help reduce jitter and foot skating.

<p align="center">
  <a href="assets/method.png"><img src="assets/method.png" width="100%" alt="CleanMDM combines motion and text conditions in a Transformer. A latent discriminator guides training, and optional contact projection refines the output." /></a>
</p>

## Installation

Start with a Python environment that has [PyTorch](https://pytorch.org/get-started/locally/), `torchvision`, and a compatible build of [PyTorch3D](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md).

```bash
git clone https://github.com/LZVSDY/CleanMDM.git
cd CleanMDM
python -m pip install -r requirements.txt
```

## Data preparation

Place SMPL clips (`.npz`) in `data/new_joints/` and matching captions (`.txt`) in `data/texts/`. Put the [SMPL model](https://smpl.is.tue.mpg.de/) in `body_models/smpl/`.

Add the split files (`train.txt`, `val.txt`) and motion statistics (`Mean_22x3.npy`, `Std_22x3.npy`) to `data/`.

## Training

Train the motion autoencoder first. CleanMDM C5 uses its checkpoint and latent statistics.

```bash
python train_ae.py --data-root data --body-model-dir body_models

AE=outputs/checkpoints/AE_2D_Causal
python train_c5.py --data-root data --body-model-dir body_models \
  --ae-checkpoint "$AE/latest.tar" \
  --latent-mean "$AE/AE_2D_Causal_Post_Mean.npy" \
  --latent-std "$AE/AE_2D_Causal_Post_Std.npy"
```

## Inference

Save the 3D joint positions of one clip in `input.npz` as an array named `noisy_motion` with shape `[T, 22, 3]`.

```bash
AE=outputs/checkpoints/AE_2D_Causal
python infer.py --input input.npz --output cleaned.npz \
  --checkpoint outputs/checkpoints/CleanMDM_C5/latest.tar \
  --ae-checkpoint "$AE/latest.tar" \
  --motion-mean data/Mean_22x3.npy --motion-std data/Std_22x3.npy \
  --latent-mean "$AE/AE_2D_Causal_Post_Mean.npy" \
  --latent-std "$AE/AE_2D_Causal_Post_Std.npy"
```

## Results

We report three metrics from [Table 1 of the paper](https://arxiv.org/pdf/2610.05411#page=7). Lower is better for all three.

| Task | Global MPJPE (mm) ↓ | Local MPJPE (mm) ↓ | FID ↓ |
| :--- | ---: | ---: | ---: |
| Automatic cleanup | 18.25 | 8.84 | 0.12 |
| Inbetweening | 42.84 | 29.28 | 0.11 |
| Multimodal cleanup | 21.95 | 15.73 | 0.11 |

### Visual comparisons

<p align="center">
  <a href="assets/comparison.png"><img src="assets/comparison.png" width="100%" alt="CleanMDM compared with GenMo on a side kick, StableMotion on a high step, and CondMDI on a transition to crawling." /></a><br />
  <sub>Each example shows the reference, input, baseline and CleanMDM output from top to bottom. Click the figure to enlarge it.</sub>
</p>

## Cite CleanMDM

```bibtex
@misc{li2026cleanmdm,
  title         = {{CleanMDM}: Clean Motion Diffusion Model for Multimodal Motion Cleanup},
  author        = {Zhe Li and Shicheng Wang and Bowen Cai and Huan Fu},
  year          = {2026},
  eprint        = {2610.05411},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2610.05411}
}
```

## Acknowledgments

We thank the authors of [Absolute Coordinates Make Motion Generation Easy](https://arxiv.org/abs/2505.19377) for the motion representation and the teams behind [CLIP](https://github.com/openai/CLIP), [SMPL](https://smpl.is.tue.mpg.de/), [PyTorch3D](https://github.com/facebookresearch/pytorch3d), and [torchdiffeq](https://github.com/rtqichen/torchdiffeq).

## Contact

If you have questions or feedback, feel free to [open an issue](https://github.com/LZVSDY/CleanMDM/issues) or reach out to [Zhe Li](https://github.com/LZVSDY) at [o3fylz@gmail.com](mailto:o3fylz@gmail.com).
