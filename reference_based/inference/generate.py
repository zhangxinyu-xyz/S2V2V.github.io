#!/usr/bin/env python
"""Stage 3 - generate a video that follows the reference motion.

z_T = sqrt(noise_prior) * z_T^inv + sqrt(1 - noise_prior) * eps,  eps ~ N(0, I) from --seed,
then 30 DDIM steps with CFG; with --guidance, every step in [--guidance_steps] adds the gradient of the sparse
motion-consistency loss to the noise estimate. Without --guidance this is the
"no motion guidance" baseline (inversion-noise initialisation only).

Outputs: <out_dir>/<prompt>/<tag>.{gif,mp4,npy,json}
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import s2v2v  # noqa: E402,F401
import torch  # noqa: E402

from s2v2v.data import default_cache_path  # noqa: E402
from s2v2v.guidance import MotionGuidance, SparseGuidanceConfig, load_reference_guidance  # noqa: E402
from s2v2v.loading import load_pipeline  # noqa: E402
from s2v2v.pipeline import S2V2VPipeline  # noqa: E402
from s2v2v.utils import save_video, slugify, video_to_uint8, write_json  # noqa: E402


@torch.no_grad()
def initial_latents(cache_path: str, noise_prior: float, num_frames: int, height: int, width: int):
    """Mix the inverted noise with fresh Gaussian noise (CPU generator, seeded before model loading)."""
    shape = (1, 4, num_frames, height // 8, width // 8)
    if noise_prior <= 0.0:
        return torch.randn(shape, dtype=torch.half)
    latents = torch.load(cache_path, map_location="cpu")["inversion_noise"].unsqueeze(0)
    assert tuple(latents.shape) == shape, f"{cache_path}: z_T of shape {tuple(latents.shape)}, expected {shape}"
    noise = torch.randn_like(latents, dtype=torch.half)
    return noise_prior ** 0.5 * latents + (1 - noise_prior) ** 0.5 * noise


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--work_dir", required=True, help="directory written by prepare_reference.py")
    p.add_argument("--prompt", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--noise_prior", type=float, default=0.9, help="weight of the inverted noise in z_T")
    p.add_argument("--guidance", default=None, help="file from build_guidance.py; omit for the baseline")
    p.add_argument("--loss_weight", type=float, default=10000.0)
    p.add_argument("--guidance_steps", type=int, nargs=2, default=[0, 30], metavar=("START", "END"),
                   help="apply the motion guidance at denoising steps START..END (inclusive)")
    p.add_argument("--local_range", type=int, default=16, help="later frames compared with each anchor")
    p.add_argument("--num_steps", type=int, default=30)
    p.add_argument("--cfg", type=float, default=12.0, help="classifier-free guidance scale")
    p.add_argument("--negative_prompt", default=None)
    p.add_argument("--height", type=int, default=384)
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--num_frames", type=int, default=16)
    p.add_argument("--num_inv_steps", type=int, default=30, help="selects the inversion cache")
    p.add_argument("--out_dir", default=None, help="default: <work_dir>/samples")
    p.add_argument("--fps", type=int, default=8)
    p.add_argument("--deterministic", action="store_true",
                   help="deterministic CUDA kernels in the guidance backward pass: repeated guided runs become "
                        "bit-identical in practice (rarely one still drifts slightly; the original code, and the "
                        "default here, vary slightly from run to run)")
    args = p.parse_args()
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False

    out_dir = args.out_dir or os.path.join(args.work_dir, "samples")
    tag = f"seed{args.seed}_np{args.noise_prior}"
    cache_path = default_cache_path(args.work_dir, args.num_inv_steps, args.height, args.width)
    if args.guidance:
        tag += f"_{os.path.splitext(os.path.basename(args.guidance))[0]}_lw{args.loss_weight}" \
               f"_steps{args.guidance_steps[0]}-{args.guidance_steps[1]}_lr{args.local_range}"
    else:
        tag += "_noguidance"
    out_path = os.path.join(out_dir, slugify(args.prompt), tag)

    torch.manual_seed(args.seed)  # before loading the models, as in the original code (see s2v2v/loading.py)
    with torch.autocast("cuda", dtype=torch.half):
        pipe = load_pipeline(args.model, S2V2VPipeline)
        latents = initial_latents(cache_path, args.noise_prior, args.num_frames, args.height, args.width)

        guidance = None
        if args.guidance:
            reference, meta = load_reference_guidance(args.guidance, device="cuda:0")
            # dense M is a softmax (also for dense files written before build_guidance.py recorded that); files
            # written before build_guidance.py recorded the rounding used the nearest cell
            after_track_format = meta["after_track_format"] if meta["use_sparse"] else "softmax"
            cfg = SparseGuidanceConfig(blocks=tuple(meta["blocks"]), use_sparse=meta["use_sparse"],
                                       sparse_range=meta["sparse_range"], use_track=meta["use_track"],
                                       after_track_format=after_track_format,
                                       temperature=meta["temperature"], normalization=meta["normalization"],
                                       point_rounding=meta.get("point_rounding", "nearest"))
            guidance = MotionGuidance(reference=reference, tracks=[[tuple(p) for p in t] for t in meta["tracks"]],
                                      cfg=cfg, loss_weight=float(args.loss_weight),
                                      step_start=args.guidance_steps[0], step_end=args.guidance_steps[1],
                                      local_range=args.local_range)

        video, losses = pipe(prompt=[args.prompt], latents=latents, height=args.height, width=args.width,
                             num_inference_steps=args.num_steps, guidance_scale=args.cfg,
                             negative_prompt=args.negative_prompt, motion_guidance=guidance)

    gif = save_video(video_to_uint8(video[0]), out_path, fps=args.fps)
    write_json({"args": vars(args), "motion_loss": losses}, out_path + ".json")
    print(f"Saved {gif}")


if __name__ == "__main__":
    main()
