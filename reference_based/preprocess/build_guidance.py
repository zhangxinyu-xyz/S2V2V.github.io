#!/usr/bin/env python
"""Stage 2 - sparse motion guidance M^ for the clicked points, from the t'=1 features.

--points is one track, "[(x0,y0), (x1,y1), ...]": the clicked point in frames 0, 1, ... on the latent grid
(48x48 for 384x384; x = column, y = row), e.g. from preprocess/pick_points.py. Every frame of the track is an anchor
frame f, compared with all later frames. Several tracks: "[[...], [...]]".

Writes --work_dir/guidance/<name>.pt = {"meta": {...}, "maps": {layer: {point: {"t{f}_t{i}": (H, W) float32}}}}.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import s2v2v  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402

from s2v2v.guidance import (SparseGuidanceConfig, layer_in_blocks, layer_sparse_range, pad_track,  # noqa: E402
                            point_name, reference_patterns)
from s2v2v.utils import parse_tracks  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work_dir", required=True)
    p.add_argument("--points", required=True, help="track(s) of (x, y) points, see above")
    p.add_argument("--name", default="sparse", help="output file name under work_dir/guidance/")
    p.add_argument("--blocks", nargs="+", default=["mid_block", "up_blocks.1", "up_blocks.2"])
    p.add_argument("--dense", action="store_true", help="dense correlation maps M instead of the sparse M^ (ablation)")
    p.add_argument("--sparse_range", type=int, default=1, help="window radius at mid-block resolution")
    p.add_argument("--no_track", action="store_true", help="window around the anchor point instead of the track")
    p.add_argument("--after_track_format", default="l1norm", choices=["l1norm", "softmax"],
                   help="normalisation of the windowed sparse patterns; the dense M is always a softmax")
    p.add_argument("--temperature", type=float, default=10.0)
    p.add_argument("--normalization", action="store_true", help="divide similarities by sqrt(C)")
    p.add_argument("--latent_height", type=int, default=48, help="grid the points are given on (H/8)")
    p.add_argument("--latent_width", type=int, default=48)
    p.add_argument("--point_rounding", default="floor", choices=["floor", "nearest"],
                   help="cell of a point on a feature map, for the reference maps here and the generated maps in "
                        "generate.py: rounded down (int()) or the nearest cell (as in the final original script, "
                        "e.g. to compare with it bit for bit)")
    args = p.parse_args()
    if args.dense:
        # The dense M is a softmax on both sides. The original dense runs used the pipeline defaults
        # (use_track False, after_track_format "softmax"); the generated patterns follow after_track_format, so
        # keeping the sparse default "l1norm" here would compare sim/sum(sim) with a softmax (and can reach NaN).
        args.after_track_format, args.no_track = "softmax", True

    cfg = SparseGuidanceConfig(blocks=tuple(args.blocks), use_sparse=not args.dense, sparse_range=args.sparse_range,
                               use_track=not args.no_track, after_track_format=args.after_track_format,
                               temperature=args.temperature, normalization=args.normalization,
                               base_h=args.latent_height, base_w=args.latent_width, point_rounding=args.point_rounding)
    tracks = parse_tracks(args.points)
    feat_dir = os.path.join(args.work_dir, "features_t1")
    layers = sorted(f[:-4] for f in os.listdir(feat_dir) if f.endswith(".npy") and layer_in_blocks(f, cfg.blocks))
    assert layers, f"no features for blocks {cfg.blocks} in {feat_dir}; run prepare_reference.py first"

    maps = {}
    for layer in layers:
        feats = np.load(os.path.join(feat_dir, f"{layer}.npy"))  # (F, H, W, C) float16
        radius = layer_sparse_range(layer, cfg.sparse_range) if cfg.use_sparse else cfg.sparse_range
        maps[layer] = {}
        for track in tracks:
            padded = pad_track(track, feats.shape[0])
            for frame, point in enumerate(track):
                patterns = reference_patterns(feats, frame, point, padded if cfg.use_track else None, radius, cfg)
                maps[layer][point_name(frame, point)] = {k: torch.from_numpy(v) for k, v in patterns.items()}
        print(f"{layer}: {feats.shape[1]}x{feats.shape[2]}, window radius {radius}")

    out = os.path.join(args.work_dir, "guidance", f"{args.name}.pt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    meta = {"tracks": tracks, "blocks": list(cfg.blocks), "use_sparse": cfg.use_sparse,
            "sparse_range": cfg.sparse_range, "use_track": cfg.use_track,
            "after_track_format": cfg.after_track_format, "temperature": cfg.temperature,
            "normalization": cfg.normalization, "point_rounding": cfg.point_rounding}
    torch.save({"meta": meta, "maps": maps}, out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
