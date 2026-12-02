"""
A compact U-Net for eps_theta(x_t, t): predicts the noise added to an image
at diffusion timestep t. Standard architecture: downsampling path -> bottleneck
-> upsampling path with skip connections, each block conditioned on t via a
sinusoidal embedding (same idea as Transformer positional encodings) fed
through a small MLP and added into the feature maps.
"""
import math

import torch
import torch.nn as nn


class SinusoidalPositionEmbeddings(nn.Module):
    """Maps a scalar timestep t to a fixed-size vector using sin/cos at
    geometrically spaced frequencies, so the network can distinguish nearby
    timesteps and generalize across the range 0..T smoothly."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        device = time.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = time[:, None].float() * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class ResidualBlock(nn.Module):
    """Two conv blocks with GroupNorm + SiLU, plus a time-embedding
    projection added in after the first conv, plus a residual skip."""

    def __init__(self, in_ch: int, out_ch: int, time_emb_dim: int, groups: int = 8):
        super().__init__()
        self.time_mlp = nn.Linear(time_emb_dim, out_ch)

        self.block1 = nn.Sequential(
            nn.GroupNorm(groups, in_ch),
            nn.SiLU(),
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
        )
        self.block2 = nn.Sequential(
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
        )
        self.res_conv = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.block1(x)
        h = h + self.time_mlp(t_emb)[:, :, None, None]
        h = self.block2(h)
        return h + self.res_conv(x)


class SelfAttention(nn.Module):
    """Plain single-head self-attention over spatial positions. Only used at
    the lowest (most downsampled) resolution, where it's cheap and helps the
    model reason about global structure."""

    def __init__(self, channels: int, groups: int = 8):
        super().__init__()
        self.norm = nn.GroupNorm(groups, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        self.scale = channels ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x))
        q, k, v = qkv.chunk(3, dim=1)
        q = q.reshape(b, c, h * w).permute(0, 2, 1)  # (b, hw, c)
        k = k.reshape(b, c, h * w)                    # (b, c, hw)
        v = v.reshape(b, c, h * w).permute(0, 2, 1)  # (b, hw, c)

        attn = torch.softmax(q @ k * self.scale, dim=-1)  # (b, hw, hw)
        out = attn @ v                                      # (b, hw, c)
        out = out.permute(0, 2, 1).reshape(b, c, h, w)
        return x + self.proj(out)


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.op = nn.Conv2d(channels, channels, 4, stride=2, padding=1)

    def forward(self, x):
        return self.op(x)


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.op = nn.ConvTranspose2d(channels, channels, 4, stride=2, padding=1)

    def forward(self, x):
        return self.op(x)


class UNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 64,
        channel_mults: tuple = (1, 2, 4),
        time_emb_dim: int = 256,
        attn_resolution_idx: int = -1,  # apply self-attn at the deepest level
    ):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        self.init_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        channels = [base_channels * m for m in channel_mults]

        # ---- down path ----
        self.downs = nn.ModuleList()
        in_ch = base_channels
        self.down_channels = [in_ch]
        for i, out_ch in enumerate(channels):
            is_last = i == len(channels) - 1
            self.downs.append(
                nn.ModuleList(
                    [
                        ResidualBlock(in_ch, out_ch, time_emb_dim),
                        ResidualBlock(out_ch, out_ch, time_emb_dim),
                        SelfAttention(out_ch) if i == len(channels) + attn_resolution_idx else nn.Identity(),
                        Downsample(out_ch) if not is_last else nn.Identity(),
                    ]
                )
            )
            in_ch = out_ch
            self.down_channels.append(in_ch)

        # ---- bottleneck ----
        self.mid_block1 = ResidualBlock(in_ch, in_ch, time_emb_dim)
        self.mid_attn = SelfAttention(in_ch)
        self.mid_block2 = ResidualBlock(in_ch, in_ch, time_emb_dim)

        # ---- up path ----
        self.ups = nn.ModuleList()
        for i, out_ch in enumerate(reversed(channels)):
            is_last = i == len(channels) - 1
            skip_ch = self.down_channels.pop()
            self.ups.append(
                nn.ModuleList(
                    [
                        ResidualBlock(in_ch + skip_ch, out_ch, time_emb_dim),
                        ResidualBlock(out_ch + skip_ch, out_ch, time_emb_dim),
                        SelfAttention(out_ch) if i == attn_resolution_idx else nn.Identity(),
                        Upsample(out_ch) if not is_last else nn.Identity(),
                    ]
                )
            )
            in_ch = out_ch

        self.final_block = nn.Sequential(
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, in_channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(t)
        x = self.init_conv(x)

        skips = [x]
        for res1, res2, attn, down in self.downs:
            x = res1(x, t_emb)
            skips.append(x)
            x = res2(x, t_emb)
            x = attn(x) if not isinstance(attn, nn.Identity) else x
            skips.append(x)
            x = down(x)

        x = self.mid_block1(x, t_emb)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t_emb)

        for res1, res2, attn, up in self.ups:
            x = torch.cat([x, skips.pop()], dim=1)
            x = res1(x, t_emb)
            x = torch.cat([x, skips.pop()], dim=1)
            x = res2(x, t_emb)
            x = attn(x) if not isinstance(attn, nn.Identity) else x
            x = up(x)

        return self.final_block(x)
