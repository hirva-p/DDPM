"""
Generate samples from a trained DDPM checkpoint, and optionally save the
full denoising trajectory (x_T -> x_0) for a single sample to visualize how
the reverse process progressively removes noise.

Usage:
    python sample.py --checkpoint checkpoints/latest.pt --num-samples 16
    python sample.py --checkpoint checkpoints/latest.pt --trajectory
"""
import argparse
from pathlib import Path

import torch
import torchvision

from ddpm.diffusion import GaussianDiffusion
from ddpm.unet import UNet


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.no_grad()
def sample_with_trajectory(diffusion: GaussianDiffusion, model, image_size: int, channels: int, n_frames: int = 10):
    device = next(model.parameters()).device
    x = torch.randn(1, channels, image_size, image_size, device=device)
    frames = []
    save_every = diffusion.timesteps // n_frames

    for i in reversed(range(diffusion.timesteps)):
        t = torch.full((1,), i, device=device, dtype=torch.long)
        x = diffusion.p_sample(model, x, t, i)
        if i % save_every == 0:
            frames.append(((x.clamp(-1, 1) + 1) / 2).cpu())

    return torch.cat(frames, dim=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--out", type=str, default="samples/generated.png")
    parser.add_argument("--trajectory", action="store_true")
    args = parser.parse_args()

    device = get_device()
    model = UNet(in_channels=1, base_channels=args.base_channels, channel_mults=(1, 2, 4)).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    diffusion = GaussianDiffusion(timesteps=args.timesteps, device=device)
    Path(args.out).parent.mkdir(exist_ok=True, parents=True)

    if args.trajectory:
        frames = sample_with_trajectory(diffusion, model, args.image_size, channels=1)
        grid = torchvision.utils.make_grid(frames, nrow=frames.shape[0])
        out_path = Path(args.out).with_name("trajectory.png")
        torchvision.utils.save_image(grid, out_path)
        print(f"Saved denoising trajectory to {out_path}")
    else:
        samples = diffusion.sample(model, image_size=args.image_size, batch_size=args.num_samples, channels=1)
        samples = (samples.clamp(-1, 1) + 1) / 2
        grid = torchvision.utils.make_grid(samples, nrow=4)
        torchvision.utils.save_image(grid, args.out)
        print(f"Saved {args.num_samples} samples to {args.out}")


if __name__ == "__main__":
    main()
