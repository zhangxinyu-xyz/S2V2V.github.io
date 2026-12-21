import ast
import json
import os
import re
from typing import List

import imageio
import numpy as np
import torch


def video_to_uint8(video: torch.Tensor) -> np.ndarray:
    """(F, 3, H, W) float in [0, 1] -> (F, H, W, 3) uint8, same truncation as the original GIF writer."""
    return (video.permute(0, 2, 3, 1).cpu() * 255).numpy().astype(np.uint8)


def save_video(frames: np.ndarray, path_no_ext: str, fps: int = 8, save_mp4: bool = True):
    """Write ``.gif`` (same imageio call as the original code), ``.mp4`` and the raw ``.npy`` frames."""
    os.makedirs(os.path.dirname(path_no_ext), exist_ok=True)
    imageio.mimsave(path_no_ext + ".gif", list(frames), "GIF", duration=1000 * 1 / fps, loop=0)
    np.save(path_no_ext + ".npy", frames)
    if save_mp4:
        try:
            imageio.mimsave(path_no_ext + ".mp4", list(frames), format="FFMPEG", fps=fps, quality=9)
        except Exception as e:  # imageio-ffmpeg missing: the .gif/.npy are the reference outputs anyway
            print(f"Could not write {path_no_ext}.mp4: {e}")
    return path_no_ext + ".gif"


def parse_tracks(text: str) -> List[List[tuple]]:
    """'[(x,y), ...]' -> one track; '[[(x,y), ...], [(x,y), ...]]' -> several tracks."""
    value = ast.literal_eval(text)
    if len(value) and isinstance(value[0], (list, tuple)) and len(value[0]) == 2 and isinstance(value[0][0], int):
        value = [value]
    return [[tuple(p) for p in track] for track in value]


def slugify(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "", text.replace(" ", "_"))[:120] or "empty_prompt"


def write_json(obj, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
