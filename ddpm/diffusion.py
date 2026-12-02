"""
Core DDPM math (Ho et al. 2020).

Forward process:  q(x_t | x_{t-1}) = N(x_t; sqrt(1-beta_t) x_{t-1}, beta_t I)
Closed form:       q(x_t | x_0)     = N(x_t; sqrt(alpha_bar_t) x_0, (1-alpha_bar_t) I)
  -> lets us jump straight to any timestep t without simulating t steps.

Reverse process:  p_theta(x_{t-1} | x_t) = N(x_{t-1}; mu_theta(x_t, t), sigma_t^2 I)
  We parameterize mu_theta via a network eps_theta(x_t, t) that predicts the
  noise added at step t (the "epsilon prediction" reparameterization from the
  paper, Eq. 11), and train with the simplified loss L_simple (Eq. 14):

      L_simple = E_{t, x_0, eps} [ || eps - eps_theta(x_t, t) ||^2 ]

  where x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) eps  (the
  reparameterization trick: sampling x_t is differentiable/closed-form given
  a standard normal eps).
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F


def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    """Linear schedule from the original DDPM paper (Sec. 4)."""
    return torch.linspace(beta_start, beta_end, timesteps)


def extract(a: torch.Tensor, t: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
    """
    Gather values from a 1-D schedule tensor `a` at indices `t` (one per
    batch element) and reshape to broadcast against a batch of images
    x_shape = (B, C, H, W). Returns shape (B, 1, 1, 1).
    """
    batch_size = t.shape[0]
    out = a.gather(-1, t)
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))


@dataclass
class GaussianDiffusion:
    timesteps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 0.02
    device: str = "cpu"

    def __post_init__(self):
        betas = linear_beta_schedule(self.timesteps, self.beta_start, self.beta_end).to(self.device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = alphas_cumprod
        self.alphas_cumprod_prev = alphas_cumprod_prev

        # q(x_t | x_0) closed form coefficients
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

        # coefficients for the reverse process mean, mu_theta (Eq. 11):
        #   mu_theta(x_t, t) = 1/sqrt(alpha_t) * (x_t - beta_t/sqrt(1-alpha_bar_t) * eps_theta(x_t, t))
        self.sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
        self.posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)

    # ---------------- forward process ----------------

    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor = None) -> torch.Tensor:
        """
        Sample x_t ~ q(x_t | x_0) using the reparameterization trick:
            x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps,  eps ~ N(0, I)
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    # ---------------- training loss ----------------

    def p_losses(self, model, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor = None) -> torch.Tensor:
        """L_simple: MSE between the true noise and the model's predicted noise."""
        if noise is None:
            noise = torch.randn_like(x_start)
        x_t = self.q_sample(x_start, t, noise=noise)
        predicted_noise = model(x_t, t)
        return F.mse_loss(predicted_noise, noise)

    # ---------------- reverse process (sampling) ----------------

    @torch.no_grad()
    def p_sample(self, model, x_t: torch.Tensor, t: torch.Tensor, t_index: int) -> torch.Tensor:
        """
        Single reverse step: sample x_{t-1} ~ p_theta(x_{t-1} | x_t).
        Algorithm 2, line 4 of the paper.
        """
        betas_t = extract(self.betas, t, x_t.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t, x_t.shape)

        predicted_noise = model(x_t, t)
        model_mean = sqrt_recip_alphas_t * (
            x_t - betas_t * predicted_noise / sqrt_one_minus_alphas_cumprod_t
        )

        if t_index == 0:
            return model_mean

        posterior_variance_t = extract(self.posterior_variance, t, x_t.shape)
        noise = torch.randn_like(x_t)
        return model_mean + torch.sqrt(posterior_variance_t) * noise

    @torch.no_grad()
    def sample(self, model, image_size: int, batch_size: int, channels: int) -> torch.Tensor:
        """Full reverse process: x_T ~ N(0, I) -> x_0, via Algorithm 2."""
        device = next(model.parameters()).device
        x = torch.randn(batch_size, channels, image_size, image_size, device=device)

        for i in reversed(range(self.timesteps)):
            t = torch.full((batch_size,), i, device=device, dtype=torch.long)
            x = self.p_sample(model, x, t, i)

        return x
