"""Model loading.

Kept step-for-step identical to the original ``initialize_pipeline`` because loading has a side effect that
matters for reproducibility: with transformers < 4.35, constructing ``CLIPTextModel`` runs the default
``nn.Linear``/``nn.Embedding`` initialisers and therefore consumes the CPU random generator. The scripts call
``torch.manual_seed(seed)`` *before* loading, exactly like the original code, so the same seed gives the same
initial noise only with the pinned transformers version (see requirements.txt).
"""
import warnings

import torch
import transformers
from packaging import version

import s2v2v  # noqa: F401  (puts the vendored diffusers on sys.path)
from diffusers import AutoencoderKL, DDIMScheduler
from transformers import CLIPTextModel, CLIPTokenizer

from .models import UNet3DConditionModel


def check_reproducibility_env():
    if version.parse(transformers.__version__) >= version.parse("4.35"):
        warnings.warn(
            f"transformers=={transformers.__version__}: the paper results were produced with transformers<4.35. "
            "Newer versions skip the default weight initialisation when loading CLIP, which shifts the CPU random "
            "stream, so a given --seed will produce a different initial noise."
        )


def load_models(model_path: str):
    """Scheduler, tokenizer, CLIP text encoder, VAE and 3D U-Net in fp32 on the CPU, loaded in the original order."""
    scheduler = DDIMScheduler.from_pretrained(model_path, subfolder="scheduler")
    tokenizer = CLIPTokenizer.from_pretrained(model_path, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(model_path, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(model_path, subfolder="vae")
    unet = UNet3DConditionModel.from_pretrained(model_path, subfolder="unet")
    return scheduler, tokenizer, text_encoder, vae, unet


def load_pipeline(model_path: str, pipeline_cls, device: str = "cuda"):
    """Load ZeroScope (scheduler, tokenizer, CLIP text encoder, VAE, 3D U-Net) into ``pipeline_cls`` in fp16."""
    check_reproducibility_env()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scheduler, tokenizer, text_encoder, vae, unet = load_models(model_path)

    for model in (vae, text_encoder, unet):
        model.requires_grad_(False)
    unet.eval()
    text_encoder.eval()
    # Non-reentrant gradient checkpointing in the U-Net blocks: saves memory when back-propagating the
    # motion-consistency loss to the latent; numerically identical to a plain forward pass.
    unet._set_gradient_checkpointing(value=True)

    pipe = pipeline_cls.from_pretrained(
        pretrained_model_name_or_path=model_path,
        scheduler=scheduler,
        tokenizer=tokenizer,
        text_encoder=text_encoder.to(device=device, dtype=torch.half),
        vae=vae.to(device=device, dtype=torch.half),
        unet=unet.to(device=device, dtype=torch.half),
    )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    return pipe
