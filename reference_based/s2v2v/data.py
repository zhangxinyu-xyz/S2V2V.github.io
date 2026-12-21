"""Reference-video loading (same decoding / resizing as the original code)."""
import os

import decord
import numpy as np
import torch
import torchvision.transforms as T
from einops import rearrange

decord.bridge.set_bridge("torch")


def load_reference_video(path: str, height: int, width: int, num_frames: int = 16) -> torch.Tensor:
    """Return the first ``num_frames`` frames of ``path`` as a float tensor (F, 3, H, W) in [-1, 1]."""
    vr = decord.VideoReader(path)
    if len(vr) < num_frames:
        raise ValueError(f"{path} has {len(vr)} frames, at least {num_frames} are needed")
    frames = vr.get_batch(list(range(num_frames)))  # (F, h, w, 3) uint8
    video = rearrange(frames, "f h w c -> f c h w")
    video = T.transforms.Resize((height, width), antialias=True)(video)
    return video / 127.5 - 1.0


def to_uint8_frames(pixel_values: torch.Tensor) -> np.ndarray:
    """(F, 3, H, W) in [-1, 1] -> (F, H, W, 3) uint8."""
    frames = ((pixel_values.float() + 1.0) * 127.5).clamp(0, 255).to(torch.uint8)
    return frames.permute(0, 2, 3, 1).cpu().numpy()


def default_cache_path(work_dir: str, num_inv_steps: int, height: int, width: int) -> str:
    # Same file name as the original pipeline, so caches from the old runs can be dropped in unchanged.
    return os.path.join(work_dir, "cached_latents", f"cached_0_step{num_inv_steps}_H{height}xW{width}.pt")
