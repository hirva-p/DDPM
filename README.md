# DDPM from scratch

A from-scratch implementation of Denoising Diffusion Probabilistic Models
(Ho et al., 2020), trained on the Kaggle Chest X-Ray Pneumonia dataset at
64x64 resolution.

## Structure

- `ddpm/diffusion.py` — the noise schedule, forward process (`q_sample`),
  training loss (`p_losses`, the simplified L_simple objective), and reverse
  sampling process (`p_sample`, `sample`).
- `ddpm/unet.py` — the eps-prediction network: a U-Net with sinusoidal
  timestep embeddings, residual blocks, and self-attention at the bottleneck.
- `ddpm/dataset.py` — loads images from a folder, grayscale, resize, scale
  to [-1, 1].
- `train.py` — training loop.
- `sample.py` — generate samples (or a denoising trajectory) from a
  checkpoint.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Getting the dataset

1. Go to https://www.kaggle.com/settings > API > "Create New Token". This
   downloads `kaggle.json`.
2. Place it at `~/.kaggle/kaggle.json` and `chmod 600 ~/.kaggle/kaggle.json`.
3. Download and unzip:

```bash
kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p data --unzip
```

This creates `data/chest_xray/{train,test,val}/{NORMAL,PNEUMONIA}/*.jpeg`.
We ignore the labels (unconditional generation) and just use every image.

## Train

```bash
python train.py --data-dir data/chest_xray --image-size 64 --epochs 50 --batch-size 32
```

Checkpoints go to `checkpoints/latest.pt`; sample grids are saved to
`samples/epoch_XXXX.png` every 5 epochs (`--sample-every`).

Runs on Apple Silicon MPS, CUDA, or CPU automatically.

## Sample from a checkpoint

```bash
python sample.py --checkpoint checkpoints/latest.pt --num-samples 16
python sample.py --checkpoint checkpoints/latest.pt --trajectory   # visualize x_T -> x_0
```

## The math, briefly

- **Forward process**: fixed Gaussian noise added over T=1000 steps. The
  closed-form `q(x_t | x_0)` lets us jump to any timestep directly:
  `x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps`.
- **Training**: sample a random timestep t and noise eps, compute x_t, and
  train a U-Net to predict eps from `(x_t, t)`. Loss is plain MSE
  (`L_simple`, Eq. 14 in the paper) — no ELBO terms needed at train time.
- **Sampling**: start from pure noise `x_T ~ N(0, I)` and iteratively apply
  the learned reverse step (Algorithm 2) for t = T-1 ... 0.
