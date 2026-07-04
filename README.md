# PGUFNet — Physics-Guided Unfolding Framework for Low-Light Image Enhancement

Official implementation of **PGUFNet (Physics-Guided Unfolding Framework Network)**, a physics-guided deep unfolding framework for low-light image enhancement.

PGUFNet minimises a jointly convex Retinex variational energy via ADMM, unrolled into **K=3** shallow unfolding stages. Rather than appending physical priors at the network boundary, PGUFNet embeds them into the computational core: the Mamba state-transition parameters are conditioned on the illumination map, a Physical Constraint Layer anchors each reflectance estimate to the Retinex baseline, an edge-guided term suppresses halo artefacts at reflectance boundaries, and a spatially adaptive guidance weight is recomputed at every stage.

Trained on a mix of **LOLv1 / LOLv2-real / LOLv2-synthetic** (2074 pairs) and evaluated on each dataset's dedicated test split.

---

## Highlights

**1. Retinex-Guided Mamba SSM.** The Mamba selective SSM parameters (∆t, Bt, Ct) are conditioned jointly on image features and the illumination map at the **state-transition core**, rather than at the feature-selection periphery as in prior Mamba-based LLIE methods. This lets integration time-scales adapt to the local signal-to-noise ratio. The illumination-guided SSM is proven spectrally stable.

**2. Physical Constraint Layer (PCL).** The Retinex constraint `I = J ⊙ L` is embedded structurally at the output of J-Block: each reflectance estimate decomposes into a Retinex baseline plus a bounded learned correction, guaranteeing a physically valid fallback under network uncertainty.

**3. Edge-Guided Regularisation.** A precomputed soft edge mask penalises illumination gradients at reflectance boundaries, suppressing halo artefacts. Solved via soft-thresholding in the ADMM auxiliary (e) subproblem; the fractional-order gradient avoids the staircase artefacts of integer-order TV.

**4. Iterative Adaptive Guidance Weight T⁽ᵏ⁾.** The spatially adaptive guidance weight is recomputed from the progressively refined illumination at every unfolding stage — an operation made affordable by the shallow K=3 design and prohibitive at the large K of traditional ADMM.

The underlying energy is shown to be **jointly convex** and the illumination-guided SSM **spectrally stable** (see the paper for proofs).

---

## Results

Quantitative comparison on three LLIE benchmarks (all baselines re-evaluated under an identical pipeline). **Bold** = best per column.

| Method | LOLv1 PSNR / SSIM / LPIPS | LOLv2-real PSNR / SSIM / LPIPS | LOLv2-syn PSNR / SSIM / LPIPS | Params (M) |
|---|---|---|---|---|
| URetinex-Net   | N/A | 21.09 / **0.858** / 0.100 | 18.25 / 0.821 / 0.196 | 0.36 |
| SNR-Net        | 21.67 / 0.731 / 0.281 | 21.48 / 0.848 / 0.157 | 24.14 / 0.927 / 0.056 | 4.01 |
| Retinexformer  | **25.07** / **0.844** / 0.132 | 22.79 / 0.838 / 0.171 | 25.65 / 0.929 / 0.059 | 1.61 |
| RetinexMamba   | 24.01 / 0.824 / 0.147 | 22.48 / 0.843 / 0.174 | 25.86 / 0.934 / 0.055 | 24.0 |
| MambaLLIE      | N/A | 22.97 / 0.843 / 0.169 | 25.85 / **0.939** / **0.049** | 2.28 |
| **PGUFNet (Ours)** | 22.21 / 0.812 / **0.113** | **24.65** / 0.824 / **0.095** | 22.88 / 0.920 / 0.061 | 11.8 |

PGUFNet attains the **best PSNR (24.65 dB)** and **best LPIPS (0.095)** on LOLv2-real, and the **leading LPIPS** on LOLv1. Full analysis, ablations, and qualitative comparisons are in the paper.

---

## Pretrained Weights

Weights are **not** stored in the Git repository (each checkpoint is ~140 MB). Download them from the [**Releases**](https://github.com/mingZY-1/PGUFNet/releases) page and place `best.pth` under `checkpoints/`:

```
checkpoints/
└── best.pth
```

Ablation checkpoints (A2 / A3 / A5) for reproducing the ablation study are also attached to the release.

---

## Installation

```
Python  >= 3.10
PyTorch >= 2.0.0
CUDA    >= 11.8   (required for GPU training; CPU works for debugging but is very slow)
```

```bash
git clone https://github.com/mingZY-1/PGUFNet.git
cd PGUFNet
pip install -r requirements.txt
```

> **Note on `mamba-ssm`.** The CUDA kernels only install on Linux + CUDA. On Windows, the code falls back to an equivalent pure-PyTorch implementation (slightly slower, intended for pipeline verification only).

---

## Dataset Preparation

Download the LOL benchmarks and arrange them as follows, then set `data.root` in the config accordingly:

```
<data_root>/
├── LOLv1/
│   ├── Train/  { input/ , target/ }      # 485 pairs
│   └── Test/   { input/ , target/ }      # 15 pairs
├── LOLv2/
│   ├── Real_captured/
│   │   ├── Train/ { Low/ , Normal/ }     # 689 pairs
│   │   └── Test/  { Low/ , Normal/ }     # 100 pairs
│   └── Synthetic/
│       ├── Train/ { Low/ , Normal/ }     # 900 pairs
│       └── Test/  { Low/ , Normal/ }     # 100 pairs
```

Low-light and normal-light images must share the same filename and extension.

---

## Training

Smoke test (2 epochs, CPU-friendly):
```bash
python train.py --config configs/config_smoke.yaml
```

Full training (needs GPU):
```bash
python train.py --config configs/config.yaml
```

Resume from a checkpoint:
```bash
python train.py --config configs/config.yaml --resume checkpoints/latest.pth
```

Training artefacts:
- `checkpoints/best.pth` — highest validation PSNR
- `checkpoints/latest.pth` — most recent epoch
- `checkpoints/epoch_XXXX.pth` — periodic backups

Training config used for the paper: AdamW, initial LR 2e-4 (cosine to 2e-6) over 200 epochs, batch size 4, 256×256 random crops, gradient clipping 1.0, mixed precision disabled for numerical stability of the ADMM penalty terms.

---

## Evaluation

Evaluate on all three test splits (full-resolution, matching the paper):
```bash
python evaluate.py --checkpoint checkpoints/best.pth --full_res
```

Specify datasets and save enhanced images:
```bash
python evaluate.py --checkpoint checkpoints/best.pth \
                   --datasets lolv1 lolv2_real \
                   --save_images results/eval_images
```

We report PSNR (↑), SSIM (↑), and LPIPS (↓), the last being the official metric of the NTIRE 2024 LLIE Challenge.

---

## Reproducing the Ablation Study

The `ablation/` directory contains configs, patch scripts, logs, and results for the five ablation variants (A1–A5) reported in the paper. Each variant disables one physical component:

| Cfg | RG-Mamba | PCL | Edge Guide | Adaptive T⁽ᵏ⁾ |
|-----|:---:|:---:|:---:|:---:|
| A1 (full) | ✓ | ✓ | ✓ | ✓ |
| A2 | ✗ | ✓ | ✓ | ✓ |
| A3 | ✓ | ✗ | ✓ | ✓ |
| A4 | ✓ | ✓ | ✗ | ✓ |
| A5 | ✓ | ✓ | ✓ | ✗ |

Per-variant training/evaluation logs are under `ablation/A*/logs/` and `ablation/A*/results/`; the corresponding checkpoints are in the Releases page.

---

## Project Structure

```
PGUFNet/
├── train.py                     # training entry
├── evaluate.py                  # evaluation entry
├── configs/
│   ├── config.yaml              # full training config
│   └── config_smoke.yaml        # quick smoke-test config
├── networks/
│   ├── pguf_net.py              # PGUFNet main network (K=3 deep unfolding)
│   ├── j_block.py               # J-Block + PCL
│   ├── l_block.py               # L-Block
│   └── retinex_mamba.py         # Retinex-Guided Mamba block
├── modules/
│   ├── fractional_grad.py       # fractional-order gradient operator
│   ├── shrink.py                # soft-threshold shrinkage
│   ├── adaptive_T.py            # iterative adaptive weight T⁽ᵏ⁾
│   ├── lsmamba_block.py         # LS-Mamba base block
│   └── radial_lsconv.py         # radial convolution module
├── losses/
│   └── total_loss.py            # composite loss (6 weighted terms)
├── stage1_retinex/
│   └── retinex.py               # training-free Retinex decomposition (Stage 0)
├── data/
│   └── dataset.py               # LOL dataset loader
├── ablation/                    # ablation variants A2–A5 (configs, logs, results)
├── checkpoints/                 # weights (download from Releases)
└── results/                     # logs and evaluation outputs
```

---

## Deployment (Windows → Linux)

Change one line in `configs/config.yaml`:

```yaml
data:
  root: '/path/to/your/lol/data'
```

On Linux you may enable mixed precision to speed up training, but note the paper used FP32 for ADMM numerical stability:

```yaml
train:
  mixed_precision: true
```

---

## Citation

If you find this work useful, please cite:

```bibtex
@article{zhu2025pgufnet,
  title   = {PGUFNet: Physics-Guided Unfolding Framework for Low-Light Image Enhancement},
  author  = {Zhu, Mingyi},
  year    = {2025}
}
```

---

## License

Released under the [MIT License](LICENSE). For academic research use.
