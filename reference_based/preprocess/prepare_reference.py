#!/usr/bin/env python
"""Stage 1 - reference video: VAE-encode, DDIM-invert (z_T) and capture the temporal features at t'=1.

Writes into --work_dir
  cached_latents/cached_0_step{N}_H{H}xW{W}.pt   {"pixel_values", "latents", "inversion_noise"} (original format)
  features_t1/<layer>.npy                         temporal-transformer outputs, (F, H_l, W_l, C_l) fp16
  reference.{gif,mp4,npy}                         the resized reference clip (for picking points / figures)
  reconstruction.*                                (--reconstruct) z_T decoded with an empty prompt, sanity check

If the cache file already exists (e.g. copied from an earlier run) it is reused, and only the features are
recomputed from its clean latents.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import s2v2v  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402

from s2v2v.data import default_cache_path, load_reference_video, to_uint8_frames  # noqa: E402
from s2v2v.inversion import ddim_invert, encode_video  # noqa: E402
from s2v2v.loading import load_pipeline  # noqa: E402
from s2v2v.pipeline import S2V2VPipeline  # noqa: E402
from s2v2v.utils import save_video, video_to_uint8, write_json  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="ZeroScope directory (cerspense/zeroscope_v2_576w)")
    p.add_argument("--video", help="reference video; not needed if the cache already exists")
    p.add_argument("--work_dir", required=True)
    p.add_argument("--height", type=int, default=384)
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--num_frames", type=int, default=16)
    p.add_argument("--num_inv_steps", type=int, default=30)
    p.add_argument("--seed", type=int, default=8551187, help="seeds the VAE posterior sample")
    p.add_argument("--overwrite", action="store_true", help="re-encode even if the cache exists")
    p.add_argument("--reconstruct", action="store_true", help="also decode z_T with an empty prompt")
    p.add_argument("--guidance_scale", type=float, default=12.0, help="CFG scale for --reconstruct")
    args = p.parse_args()

    cache_path = default_cache_path(args.work_dir, args.num_inv_steps, args.height, args.width)
    feat_dir = os.path.join(args.work_dir, "features_t1")
    os.makedirs(feat_dir, exist_ok=True)

    torch.manual_seed(args.seed)
    with torch.autocast("cuda", dtype=torch.half):
        pipe = load_pipeline(args.model, S2V2VPipeline)
        with torch.no_grad():
            if os.path.exists(cache_path) and not args.overwrite:
                print(f"Reusing {cache_path}")
                cache = torch.load(cache_path, map_location="cpu")
                _, features = ddim_invert(pipe, cache["latents"].unsqueeze(0), args.num_inv_steps, prompt="",
                                         capture_features=True)
            else:
                assert args.video, "--video is required to build the cache"
                pixel_values = load_reference_video(args.video, args.height, args.width, args.num_frames)
                pixel_values = pixel_values.to("cuda", dtype=torch.float16)
                latents = encode_video(pipe, pixel_values)
                z_T, features = ddim_invert(pipe, latents, args.num_inv_steps, prompt="", capture_features=True)
                cache = {"pixel_values": pixel_values.cpu(), "latents": latents.cpu()[0],
                         "inversion_noise": z_T.cpu()[0]}
                os.makedirs(os.path.dirname(cache_path), exist_ok=True)
                torch.save(cache, cache_path)
                print(f"Saved {cache_path}")

        for name, feat in features.items():
            np.save(os.path.join(feat_dir, f"{name}.npy"), feat.numpy())
        meta = {"layers": {k: list(v.shape) for k, v in features.items()}, "seed": args.seed,
                "num_inv_steps": args.num_inv_steps, "video": args.video, "height": args.height, "width": args.width}
        write_json(meta, os.path.join(feat_dir, "meta.json"))
        print(f"Saved {len(features)} feature maps to {feat_dir}")
        save_video(to_uint8_frames(cache["pixel_values"]), os.path.join(args.work_dir, "reference"))

        if args.reconstruct:
            video, _ = pipe(prompt=[""], latents=cache["inversion_noise"].unsqueeze(0), height=args.height,
                            width=args.width, num_inference_steps=args.num_inv_steps,
                            guidance_scale=args.guidance_scale)
            save_video(video_to_uint8(video[0]), os.path.join(args.work_dir, "reconstruction"))


if __name__ == "__main__":
    main()
