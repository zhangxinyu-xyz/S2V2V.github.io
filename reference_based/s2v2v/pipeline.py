"""S2V2V sampler for ZeroScope / ModelScope-T2V: the guided denoising loop.

At every guided step t:
  1. eps_u = eps_theta(z_t, t, "")                         (no grad)
  2. eps_c = eps_theta(z_t, t, y)  with z_t.requires_grad  -> temporal features of the guidance blocks
  3. M'^  = correlation patterns of the generated features  (guidance.generated_patterns)
  4. L_p  = weighted MSE(M'^, M^)                            (sparse motion-consistency loss)
  5. eps  = eps_u + w_cfg (eps_c - eps_u)                    (classifier-free guidance)
  6. z_{t-1} = DDIM(eps - s * sqrt(1 - alpha_bar_t) * grad_z L_p)   (scheduler.guided_ddim_step)
Unguided steps (or ``motion_guidance=None``) are plain batched CFG + DDIM, identical to diffusers'
TextToVideoSDPipeline (with ``motion_guidance=None`` the latents also keep their dtype, as there).

Must be called under ``torch.autocast("cuda", dtype=torch.float16)``, like the original runs.
"""
from typing import List, Optional, Union

import torch
from transformers import CLIPTextModel, CLIPTokenizer

import s2v2v  # noqa: F401
from diffusers.loaders import StableDiffusionLoraLoaderMixin, TextualInversionLoaderMixin
from diffusers.models import AutoencoderKL, UNet3DConditionModel
from diffusers.pipelines.pipeline_utils import DiffusionPipeline, StableDiffusionMixin
from diffusers.schedulers import KarrasDiffusionSchedulers
from diffusers.video_processor import VideoProcessor

from .guidance import (MotionGuidance, generated_patterns, layer_in_blocks, layer_sparse_range,
                       point_name, sparse_motion_consistency_loss)
from .inversion import TEMPORAL_MODULE
from .scheduler import guided_ddim_step


class S2V2VPipeline(DiffusionPipeline, StableDiffusionMixin, TextualInversionLoaderMixin, StableDiffusionLoraLoaderMixin):
    model_cpu_offload_seq = "text_encoder->unet->vae"

    def __init__(self, vae: AutoencoderKL, text_encoder: CLIPTextModel, tokenizer: CLIPTokenizer,
                 unet: UNet3DConditionModel, scheduler: KarrasDiffusionSchedulers):
        super().__init__()
        self.register_modules(vae=vae, text_encoder=text_encoder, tokenizer=tokenizer, unet=unet, scheduler=scheduler)
        self.vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1)
        self.video_processor = VideoProcessor(do_resize=False, vae_scale_factor=self.vae_scale_factor)

    # ------------------------------------------------------------------------------------------------------------------
    # text / latents / decoding (same as diffusers' TextToVideoSDPipeline)
    # ------------------------------------------------------------------------------------------------------------------
    def encode_prompt(self, prompt: List[str], device, do_classifier_free_guidance: bool,
                      negative_prompt: Optional[List[str]] = None):
        batch_size = len(prompt)
        prompt = self.maybe_convert_prompt(prompt, self.tokenizer)
        text_inputs = self.tokenizer(prompt, padding="max_length", max_length=self.tokenizer.model_max_length,
                                     truncation=True, return_tensors="pt")
        use_mask = getattr(self.text_encoder.config, "use_attention_mask", False)
        attention_mask = text_inputs.attention_mask.to(device) if use_mask else None
        prompt_embeds = self.text_encoder(text_inputs.input_ids.to(device), attention_mask=attention_mask)[0]
        prompt_embeds = prompt_embeds.to(dtype=self.text_encoder.dtype, device=device)

        negative_prompt_embeds = None
        if do_classifier_free_guidance:
            uncond_tokens = [""] * batch_size if negative_prompt is None else negative_prompt
            uncond_tokens = self.maybe_convert_prompt(uncond_tokens, self.tokenizer)
            uncond_input = self.tokenizer(uncond_tokens, padding="max_length", max_length=prompt_embeds.shape[1],
                                          truncation=True, return_tensors="pt")
            attention_mask = uncond_input.attention_mask.to(device) if use_mask else None
            negative_prompt_embeds = self.text_encoder(uncond_input.input_ids.to(device), attention_mask=attention_mask)[0]
            negative_prompt_embeds = negative_prompt_embeds.to(dtype=self.text_encoder.dtype, device=device)
        return prompt_embeds, negative_prompt_embeds

    def decode_latents(self, latents):
        latents = 1 / self.vae.config.scaling_factor * latents
        batch_size, channels, num_frames, height, width = latents.shape
        latents = latents.permute(0, 2, 1, 3, 4).reshape(batch_size * num_frames, channels, height, width)
        image = self.vae.decode(latents).sample
        video = image[None, :].reshape((batch_size, num_frames, -1) + image.shape[2:]).permute(0, 2, 1, 3, 4)
        return video.float()

    # ------------------------------------------------------------------------------------------------------------------
    # one denoising step
    # ------------------------------------------------------------------------------------------------------------------
    def _unguided_eps(self, latents, t, prompt_embeds, guidance_scale):
        with torch.no_grad():
            latent_model_input = torch.cat([latents] * 2) if self.do_classifier_free_guidance else latents
            latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)
            # No cast to latents.dtype: CFG runs in the U-Net's fp16 output dtype, as in diffusers'
            # TextToVideoSDPipeline (which the original code used for the unguided baseline).
            noise_pred = self.unet(latent_model_input, t, encoder_hidden_states=prompt_embeds,
                                   return_dict=True).sample
            if self.do_classifier_free_guidance:
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
        return latents, noise_pred

    def _guided_eps(self, latents, t, prompt_embeds, guidance_scale, guidance: MotionGuidance, num_frames):
        latent_model_input = latents.clone().detach()
        latent_model_input.requires_grad = True
        latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)
        latents = self.scheduler.scale_model_input(latents, t)

        with torch.no_grad():  # unconditional branch: no gradient (saves memory)
            noise_pred_uncond = self.unet(latents, t, encoder_hidden_states=prompt_embeds[[0]]).sample.to(latents.dtype)

        latent_model_input.requires_grad = True
        noise_pred_text = self.unet(latent_model_input, t, encoder_hidden_states=prompt_embeds[[1]],
                                    return_dict=True).sample.to(latents.dtype)

        generated = self._generated_patterns(guidance, num_frames)
        loss = sparse_motion_consistency_loss(generated, guidance.reference, guidance.loss_weight)
        gradient = torch.autograd.grad(loss, latent_model_input, allow_unused=True)[0]
        assert gradient is not None, "the motion loss does not depend on the latent"
        score = gradient.detach()

        if self.do_classifier_free_guidance:
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
        else:
            noise_pred = noise_pred_text
        return latents, noise_pred, score, loss

    def _generated_patterns(self, guidance: MotionGuidance, num_frames):
        """M'^ for every guidance layer and anchor point, from the features of the last (conditional) U-Net pass."""
        out = {}
        for name, module in self.unet.named_modules():
            if TEMPORAL_MODULE not in type(module).__name__ or not layer_in_blocks(name, guidance.cfg.blocks):
                continue
            radius = layer_sparse_range(name, guidance.cfg.sparse_range) if guidance.cfg.use_sparse \
                else guidance.cfg.sparse_range
            feats = torch.split(module.hidden_states.permute(0, 2, 3, 1), num_frames)  # per sample: (F, H, W, C)
            for idx, sample_feats in enumerate(feats):
                layer_maps = out.setdefault(idx, {}).setdefault(name, {})
                for frame, point, track in guidance.anchors(num_frames):
                    pname = point_name(frame, point)
                    if pname in layer_maps:
                        continue
                    layer_maps[pname] = generated_patterns(
                        sample_feats, frame, point, track if guidance.cfg.use_track else None, radius,
                        guidance.cfg, local_range=guidance.local_range)
        return out

    # ------------------------------------------------------------------------------------------------------------------
    def __call__(self, prompt: Union[str, List[str]], latents: torch.Tensor, height: int = 384, width: int = 384,
                 num_inference_steps: int = 30, guidance_scale: float = 12.0,
                 negative_prompt: Optional[Union[str, List[str]]] = None,
                 motion_guidance: Optional[MotionGuidance] = None, verbose: bool = True):
        """Returns (video (B, F, 3, H, W) float in [0, 1], list of (step, loss) for guided steps)."""
        prompt = [prompt] if isinstance(prompt, str) else prompt
        if isinstance(negative_prompt, str):
            negative_prompt = [negative_prompt]
        if motion_guidance is not None:
            # base grid of the point coordinates = latent resolution (48 x 48 for 384 x 384)
            motion_guidance.cfg.base_h, motion_guidance.cfg.base_w = height / 8.0, width / 8.0

        device = self._execution_device
        self.do_classifier_free_guidance = guidance_scale > 1.0
        prompt_embeds, negative_prompt_embeds = self.encode_prompt(prompt, device, self.do_classifier_free_guidance,
                                                                   negative_prompt)
        if self.do_classifier_free_guidance:
            prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds])

        self.scheduler.set_timesteps(num_inference_steps, device=device)
        # The original code ran the unguided baseline with diffusers' TextToVideoSDPipeline, which keeps the latents'
        # dtype (fp32 when they come from the inversion cache), and the guided runs with its own pipeline, which casts
        # them to fp16. Both are kept so that either result is reproduced exactly.
        latents = latents.to(device)
        if motion_guidance is not None:
            latents = latents.to(prompt_embeds.dtype)
        latents = latents * self.scheduler.init_noise_sigma
        num_frames = latents.shape[2]

        losses = []
        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(self.scheduler.timesteps):
                if motion_guidance is not None and motion_guidance.active(i):
                    latents, noise_pred, score, loss = self._guided_eps(
                        latents, t, prompt_embeds, guidance_scale, motion_guidance, num_frames)
                    losses.append((i, loss.item()))
                    if verbose:
                        print(f"step {i}: motion loss {losses[-1][1]}")
                    grad_scale = motion_guidance.grad_scale
                else:
                    latents, noise_pred = self._unguided_eps(latents, t, prompt_embeds, guidance_scale)
                    score, grad_scale = None, 0.0
                latents = guided_ddim_step(self.scheduler, noise_pred, t, latents, score=score,
                                           guidance_scale=grad_scale).detach()
                progress_bar.update()

        with torch.no_grad():
            video = self.video_processor.postprocess_video(video=self.decode_latents(latents), output_type="pt")
        self.maybe_free_model_hooks()
        return video, losses
