"""Double sparse guidance: correlation patterns of sparse points, refined in a local window.

Notation
  F            temporal-transformer features of one layer, (num_frames, H, W, C)
  p = (x, y)   a sparse point in latent-grid coordinates (0..W_lat-1, 0..H_lat-1; 48x48 for 384x384 videos),
               given for an anchor frame f; a *track* gives one point per frame.
  M_i          correlation of p's feature in frame f with every position of a later frame i
  M^_i         M_i restricted to a window around the tracked point in frame i, re-normalised
  L_p          sum_f sum_i || M'^_i - M^_i ||^2 between generated and reference patterns

Two implementations of the same pattern exist on purpose:
  * ``reference_patterns`` (numpy, float32) builds M^ once from the inverted reference video;
  * ``generated_patterns`` (torch, differentiable, runs under fp16 autocast) builds M'^ inside every guided
    denoising step.
They reproduce the two original code paths operation by operation (including the numpy spectral norm and the
autocast dtypes), because the published results depend on those exact numerics.

Implementation details that differ from the paper's notation
  * The softmax temperature is applied as a multiplier: exp(sim * temperature) (default 10).
  * After masking, ``after_track_format="l1norm"`` re-normalises with the L1 norm (the paper's
    M^ / ||M^||_1); ``"softmax"`` uses a tempered softmax instead.
  * The window radius is given at mid-block resolution (``sparse_range``) and scaled per layer
    (SPARSE_RANGE_SCALE), i.e. the same image area at every layer.
"""
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

# Window radius at each U-Net block relative to the mid block (the downsampling factor relative to it).
SPARSE_RANGE_SCALE = {
    "down_blocks.0": 8,
    "down_blocks.1": 4,
    "down_blocks.2": 2,
    "mid_block": 1,
    "up_blocks.1": 2,
    "up_blocks.2": 4,
    "up_blocks.3": 8,
}

Point = Tuple[int, int]


def block_of(layer_name: str) -> str:
    """'up_blocks.1.temp_attentions.2' -> 'up_blocks.1', 'mid_block.temp_attentions.0' -> 'mid_block'."""
    return "mid_block" if layer_name.startswith("mid_block") else ".".join(layer_name.split(".")[:2])


def layer_in_blocks(layer_name: str, blocks: Sequence[str]) -> bool:
    return any(block in layer_name for block in blocks)


def layer_sparse_range(layer_name: str, sparse_range: int) -> int:
    return int(sparse_range * SPARSE_RANGE_SCALE[block_of(layer_name)])


def pad_track(track: Sequence[Point], num_frames: int) -> List[Point]:
    """Point positions for all ``num_frames`` frames.

    Kept identical to the original code: a track shorter than ``num_frames`` is extended with its last
    ``num_frames - len(track)`` points (for the usual 15-point track of a 16-frame clip, the last point is
    repeated once).
    """
    track = list(track)
    if len(track) < num_frames:
        return track + track[-(num_frames - len(track)):]
    return track[:num_frames]


def point_name(frame: int, point: Point) -> str:
    return f"frame{frame}_{point[0]}x{point[1]}"


def _grid_index(point: Point, H: int, W: int, base_h: float, base_w: float,
                rounding: str = "floor") -> Tuple[int, int]:
    """(x, y) on the base latent grid -> (row, col) on an H x W feature map: rounded down, or the nearest cell."""
    to_int = {"floor": int, "nearest": round}[rounding]
    return min(to_int(point[1] / base_h * H), H - 1), min(to_int(point[0] / base_w * W), W - 1)


@dataclass
class SparseGuidanceConfig:
    """Hyper-parameters shared by the reference patterns and the guided generation."""
    blocks: Tuple[str, ...] = ("mid_block", "up_blocks.1", "up_blocks.2")
    use_sparse: bool = True             # sparse M^ instead of the dense M
    sparse_range: int = 1               # window radius at mid-block resolution
    use_track: bool = True              # centre the window on the tracked point of each frame
    after_track_format: str = "l1norm"  # "l1norm" (paper) or "softmax"
    temperature: float = 10.0           # softmax temperature tau (used as a multiplier)
    normalization: bool = False         # divide similarities by sqrt(C) (off in the paper setting)
    base_h: float = 48.0                # latent grid the points are given on
    base_w: float = 48.0
    point_rounding: str = "floor"       # point -> feature-map cell, for the reference and the generated maps:
                                        # "floor" (int()) or "nearest" (as in the final original script)


# ----------------------------------------------------------------------------------------------------------------------
# Reference patterns M^ (numpy, computed once)
# ----------------------------------------------------------------------------------------------------------------------
def reference_patterns(features: np.ndarray, anchor_frame: int, point: Point, track: Optional[List[Point]],
                       sparse_range: int, cfg: SparseGuidanceConfig) -> Dict[str, np.ndarray]:
    """Correlation patterns of one point for one layer. ``features``: (F, H, W, C) float16.

    Returns ``{"t{f}_t{i}": (H, W) float32}`` for every later frame i > f.
    """
    num_frames, H, W, dim = features.shape
    patterns = {}
    row, col = _grid_index(point, H, W, cfg.base_h, cfg.base_w, cfg.point_rounding)
    query = features[anchor_frame][row, col, :][np.newaxis, :].astype(np.float32)
    query = query / np.linalg.norm(query, ord=2)
    for i in range(anchor_frame + 1, num_frames):
        keys = features[i].reshape(-1, dim).astype(np.float32)
        keys = keys / np.linalg.norm(keys, ord=2, axis=1, keepdims=True)
        sim = np.dot(query, keys.T)  # (1, H*W) cosine similarity
        if cfg.normalization:
            sim = sim / np.sqrt(dim)

        if cfg.use_sparse:
            sim = sim.reshape(H, W)
            sim = (sim - sim.min()) / (sim.max() - sim.min())
            centre = track[i] if cfg.use_track else point
            cy, cx = _grid_index(centre, H, W, cfg.base_h, cfg.base_w, cfg.point_rounding)
            mask = np.ones((H, W)) * 1e-6
            mask[max(0, cy - sparse_range):min(H, cy + sparse_range + 1),
                 max(0, cx - sparse_range):min(W, cx + sparse_range + 1)] = 1
            sim = (sim * mask.astype(sim.dtype)).flatten()[np.newaxis]
            if cfg.after_track_format == "l1norm":
                pattern = sim / np.linalg.norm(sim, ord=1, axis=1, keepdims=True)
            else:
                pattern = np.exp(sim * cfg.temperature) / np.sum(np.exp(sim * cfg.temperature), axis=1, keepdims=True)
        else:
            pattern = np.exp(sim * cfg.temperature) / np.sum(np.exp(sim * cfg.temperature), axis=1, keepdims=True)
        patterns[f"t{anchor_frame}_t{i}"] = pattern.reshape(H, W)
    return patterns


# ----------------------------------------------------------------------------------------------------------------------
# Generated patterns M'^ (torch, differentiable; called under torch.autocast(fp16))
# ----------------------------------------------------------------------------------------------------------------------
def generated_patterns(features: torch.Tensor, anchor_frame: int, point: Point, track: Optional[List[Point]],
                       sparse_range: int, cfg: SparseGuidanceConfig, local_range: Optional[int] = None
                       ) -> Dict[str, torch.Tensor]:
    """Same as ``reference_patterns`` on the features of the noisy latent (F, H, W, C), keeping the graph."""
    num_frames, H, W, dim = features.shape
    patterns = {}
    row, col = _grid_index(point, H, W, cfg.base_h, cfg.base_w, cfg.point_rounding)
    for i in range(anchor_frame + 1, num_frames):
        if local_range is not None and len(patterns) >= local_range:
            break
        query = features[anchor_frame].reshape(H, W, dim)[row, col, :].unsqueeze(0)
        keys = features[i].reshape(H, W, dim).reshape(-1, dim)
        query = torch.nn.functional.normalize(query.to(torch.float32), p=2.0, dim=-1, eps=1e-12)
        keys = torch.nn.functional.normalize(keys.to(torch.float32), p=2.0, dim=-1, eps=1e-12)
        sim = torch.matmul(query, keys.t())  # fp16 under autocast, as in the original runs
        if cfg.normalization:
            sim = sim / math.sqrt(query.shape[1])

        if cfg.use_sparse:
            sim = sim.reshape(H, W)
            sim = (sim - sim.min()) / (sim.max() - sim.min())
            centre = track[i] if cfg.use_track else point
            cy, cx = _grid_index(centre, H, W, cfg.base_h, cfg.base_w, cfg.point_rounding)
            mask = torch.ones_like(sim) * 1e-6
            mask[max(0, cy - sparse_range):min(H, cy + sparse_range + 1),
                 max(0, cx - sparse_range):min(W, cx + sparse_range + 1)] = 1
            sim = (sim * mask.to(sim.dtype)).flatten().unsqueeze(0)

        if cfg.after_track_format == "l1norm":
            pattern = sim / torch.sum(sim)
        else:
            pattern = torch.exp(sim * cfg.temperature) / torch.sum(torch.exp(sim * cfg.temperature), dim=1, keepdims=True)
        patterns[f"t{anchor_frame}_t{i}"] = pattern.reshape(H, W)
    return patterns


# ----------------------------------------------------------------------------------------------------------------------
# Guidance bundle and loss
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class MotionGuidance:
    """Everything the guided sampler needs.

    ``reference``: {layer: {point_name: {"t{f}_t{i}": (H, W) tensor}}}
    ``tracks``:    list of tracks; each track is a list of (x, y) points, one per anchor frame 0..K-1.
    """
    reference: Dict[str, Dict[str, Dict[str, torch.Tensor]]]
    tracks: List[List[Point]]
    cfg: SparseGuidanceConfig = field(default_factory=SparseGuidanceConfig)
    loss_weight: float = 10000.0        # weight of L_p
    step_start: int = 0                 # apply guidance for denoising steps start..end (inclusive)
    step_end: int = 30
    local_range: Optional[int] = 16     # number of later frames compared with each anchor
    grad_scale: float = 1.0             # extra scale on the gradient inside the DDIM step

    def active(self, step_index: int) -> bool:
        return self.step_start <= step_index <= self.step_end

    def anchors(self, num_frames: int):
        """Yield (anchor_frame, point, padded_track) in the original iteration order."""
        for track in self.tracks:
            padded = pad_track(track, num_frames)
            for frame, point in enumerate(track):
                yield frame, tuple(point), padded


def load_reference_guidance(path: str, device, dtype=torch.float16):
    """Load the file written by ``preprocess/build_guidance.py``; maps are cast to fp16 like in the original code."""
    data = torch.load(path, map_location="cpu")
    reference = {
        layer: {pname: {pair: m.to(dtype).to(device) for pair, m in pairs.items()} for pname, pairs in points.items()}
        for layer, points in data["maps"].items()
    }
    return reference, data["meta"]


def sparse_motion_consistency_loss(generated, reference, weight: float) -> torch.Tensor:
    """L_p, the mean of weighted per-pair MSEs. ``generated`` = {batch_idx: {layer: {point: {pair: map}}}}."""
    losses = []
    for idx in range(len(generated)):
        for layer, points in generated[idx].items():
            for pname, pairs in points.items():
                for pair, gen_map in pairs.items():
                    ref_map = reference[layer][pname][pair]
                    losses.append(torch.nn.functional.mse_loss(gen_map.to(ref_map.device), ref_map))
    weights = (torch.ones(len(losses)) * weight).to(losses[-1].device)
    return (torch.stack(losses) * weights).mean()
