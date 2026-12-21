"""DDIM inversion of the reference video and extraction of temporal-attention features.

Initialisation:
  i)   z_ref = Encoder(x_ref)
  ii)  z_T   = DDIM-inversion(z_ref)                    -> initial noise for generation
  iii) z_t'  = first inversion step (t' = 1)
  iv)  F     = outputs of the temporal transformer blocks of eps_theta(z_t', t', "")  -> features for the maps M
The first U-Net call of the inversion loop is exactly the 1-step denoising pass of iv), so the features are
captured there instead of running a second inversion.
"""
from typing import Dict, Optional

import torch
from einops import rearrange
from tqdm import tqdm

import s2v2v  # noqa: F401
from diffusers import DDIMScheduler

TEMPORAL_MODULE = "TransformerTemporalModel"


def temporal_layer_names(unet):
    """Names of the temporal transformer blocks (``*.temp_attentions.*``), in ``named_modules`` order."""
    return [
        name
        for name, module in unet.named_modules()
        if TEMPORAL_MODULE in type(module).__name__ and "transformer_in" not in name
    ]


def collect_temporal_features(unet, layer_names=None) -> Dict[str, torch.Tensor]:
    """Outputs of the temporal transformer blocks from the last U-Net call, each (B*F, C, H, W)."""
    feats = {}
    for name, module in unet.named_modules():
        if TEMPORAL_MODULE in type(module).__name__ and "transformer_in" not in name:
            if layer_names is None or name in layer_names:
                feats[name] = module.hidden_states
    return feats


@torch.no_grad()
def encode_video(pipe, pixel_values: torch.Tensor) -> torch.Tensor:
    """(F, 3, H, W) in [-1, 1] -> latent (1, 4, F, H/8, W/8). Samples from the VAE posterior (CUDA RNG)."""
    t = pixel_values.unsqueeze(0).to("cuda", dtype=torch.float16)
    video_length = t.shape[1]
    t = rearrange(t, "b f c h w -> (b f) c h w")
    latents = pipe.vae.eval().to(t.device).encode(t).latent_dist.sample()
    latents = rearrange(latents, "(b f) c h w -> b c f h w", f=video_length)
    return latents * 0.18215


@torch.no_grad()
def _text_embedding(pipe, prompt: str) -> torch.Tensor:
    text_input = pipe.tokenizer(
        [prompt], padding="max_length", max_length=pipe.tokenizer.model_max_length, truncation=True, return_tensors="pt"
    )
    return pipe.text_encoder(text_input.input_ids.to(pipe.device))[0]


def _next_step(model_output, timestep, sample, ddim_scheduler):
    timestep, next_timestep = (
        min(timestep - ddim_scheduler.config.num_train_timesteps // ddim_scheduler.num_inference_steps, 999),
        timestep,
    )
    alpha_prod_t = ddim_scheduler.alphas_cumprod[timestep] if timestep >= 0 else ddim_scheduler.final_alpha_cumprod
    alpha_prod_t_next = ddim_scheduler.alphas_cumprod[next_timestep]
    beta_prod_t = 1 - alpha_prod_t
    next_original_sample = (sample - beta_prod_t**0.5 * model_output) / alpha_prod_t**0.5
    next_sample_direction = (1 - alpha_prod_t_next) ** 0.5 * model_output
    return alpha_prod_t_next**0.5 * next_original_sample + next_sample_direction


@torch.no_grad()
def ddim_invert(pipe, latents: torch.Tensor, num_steps: int, prompt: str = "", capture_features: bool = False,
                feature_layers: Optional[list] = None):
    """Invert clean latents to noise with ``num_steps`` DDIM steps.

    Returns ``(z_T, features)``; ``features`` are the temporal-block outputs of the first (t'=1) step when
    ``capture_features`` is set, each moved to CPU and reshaped to (F, H, W, C) fp16.
    """
    ddim_scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    ddim_scheduler.set_timesteps(num_steps)
    cond = _text_embedding(pipe, prompt)
    num_frames = latents.shape[2]

    latent = latents.to(pipe.device).clone().detach()
    features = None
    for i in tqdm(range(num_steps), desc="DDIM inversion"):
        t = ddim_scheduler.timesteps[len(ddim_scheduler.timesteps) - i - 1]
        noise_pred = pipe.unet(latent, t, encoder_hidden_states=cond)["sample"]
        if capture_features and i == 0:
            features = {
                name: torch.stack(feat.split(num_frames))[0].permute(0, 2, 3, 1).cpu()  # (F, H, W, C)
                for name, feat in collect_temporal_features(pipe.unet, feature_layers).items()
            }
        latent = _next_step(noise_pred, t, latent, ddim_scheduler)
    return latent, features
