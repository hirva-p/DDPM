"""
Train a DDPM on the chest X-ray dataset.

Usage:
    python train.py --data-dir data/chest_xray --epochs 50 --image-size 64
"""
import argparse
from pathlib import Path

import torch
import torchvision
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from ddpm.dataset import ImageFolderFlat
from ddpm.diffusion import GaussianDiffusion
from ddpm.unet import UNet


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data/chest_xray")
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--sample-every", type=int, default=5)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--sample-dir", type=str, default="samples")
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    device = get_device()
    print(f"Using device: {device}")

    Path(args.checkpoint_dir).mkdir(exist_ok=True, parents=True)
    Path(args.sample_dir).mkdir(exist_ok=True, parents=True)

    dataset = ImageFolderFlat(args.data_dir, image_size=args.image_size)
    print(f"Dataset size: {len(dataset)} images")
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=4,
        pin_memory=(device == "cuda"), drop_last=True,
    )

    model = UNet(in_channels=1, base_channels=args.base_channels, channel_mults=(1, 2, 4)).to(device)
    diffusion = GaussianDiffusion(timesteps=args.timesteps, device=device)
    optimizer = AdamW(model.parameters(), lr=args.lr)

    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        pbar = tqdm(loader, desc=f"epoch {epoch}")
        running_loss = 0.0
        for step, x in enumerate(pbar):
            x = x.to(device)
            t = torch.randint(0, args.timesteps, (x.shape[0],), device=device).long()

            optimizer.zero_grad()
            loss = diffusion.p_losses(model, x, t)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            pbar.set_postfix(loss=running_loss / (step + 1))

        ckpt_path = Path(args.checkpoint_dir) / "latest.pt"
        torch.save(
            {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch, "args": vars(args)},
            ckpt_path,
        )

        if (epoch + 1) % args.sample_every == 0 or epoch == args.epochs - 1:
            model.eval()
            samples = diffusion.sample(model, image_size=args.image_size, batch_size=16, channels=1)
            samples = (samples.clamp(-1, 1) + 1) / 2  # back to [0, 1] for saving
            grid = torchvision.utils.make_grid(samples, nrow=4)
            torchvision.utils.save_image(grid, Path(args.sample_dir) / f"epoch_{epoch:04d}.png")
            print(f"Saved sample grid for epoch {epoch}")


if __name__ == "__main__":
    main()
