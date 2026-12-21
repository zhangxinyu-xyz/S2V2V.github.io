"""DDIM step with classifier guidance on the noise estimate.

    eps_hat = eps_theta(z_t, t, y) - s * sqrt(1 - alpha_bar_t) * grad_{z_t} L_p(z_t)

then the usual deterministic DDIM update (eta = 0). With ``score=None`` this is exactly ``DDIMScheduler.step``.
"""
from typing import Optional

import torch


@torch.no_grad()
def guided_ddim_step(scheduler, model_output: torch.Tensor, timestep, sample: torch.Tensor,
                     score: Optional[torch.Tensor] = None, guidance_scale: float = 1.0, eta: float = 0.0):
    if scheduler.num_inference_steps is None:
        raise ValueError("Run `set_timesteps` before stepping the scheduler.")

    prev_timestep = timestep - scheduler.config.num_train_timesteps // scheduler.num_inference_steps
    alpha_prod_t = scheduler.alphas_cumprod[timestep]
    alpha_prod_t_prev = scheduler.alphas_cumprod[prev_timestep] if prev_timestep >= 0 else scheduler.final_alpha_cumprod
    beta_prod_t = 1 - alpha_prod_t

    if scheduler.config.prediction_type != "epsilon":
        raise NotImplementedError("Only epsilon-prediction models (ZeroScope) are supported.")
    pred_original_sample = (sample - beta_prod_t ** (0.5) * model_output) / alpha_prod_t ** (0.5)
    pred_epsilon = model_output

    if scheduler.config.thresholding:
        pred_original_sample = scheduler._threshold_sample(pred_original_sample)
    elif scheduler.config.clip_sample:
        pred_original_sample = pred_original_sample.clamp(
            -scheduler.config.clip_sample_range, scheduler.config.clip_sample_range
        )

    variance = scheduler._get_variance(timestep, prev_timestep)
    std_dev_t = eta * variance ** (0.5)
    if eta > 0:
        raise NotImplementedError("S2V2V uses deterministic DDIM (eta = 0).")

    # Classifier guidance with the gradient of the sparse motion-consistency loss.
    if score is not None and guidance_scale > 0.0:
        assert pred_epsilon.shape == score.shape
        pred_epsilon = pred_epsilon - guidance_scale * (1 - alpha_prod_t) ** (0.5) * score

    pred_sample_direction = (1 - alpha_prod_t_prev - std_dev_t**2) ** (0.5) * pred_epsilon
    return alpha_prod_t_prev ** (0.5) * pred_original_sample + pred_sample_direction
