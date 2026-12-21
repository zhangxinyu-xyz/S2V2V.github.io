#!/bin/bash
# S2V2V with a reference video on ZeroScope (3D U-Net), training-free.
#
#   bash run_s2v2v.sh configs/ucf_lifting.sh               # all stages
#   STAGES="3" bash run_s2v2v.sh configs/ucf_lifting.sh    # only re-generate (stages 1-2 are cached)
#   BASELINE=1 bash run_s2v2v.sh configs/ucf_lifting.sh    # also the baseline without motion guidance
#
# Stage 1  preprocess/prepare_reference.py  VAE-encode and DDIM-invert the clip (z_T), temporal features at t'=1
# Stage 2  preprocess/build_guidance.py     sparse motion guidance M^ of the clicked track
# Stage 3  inference/generate.py            denoising guided by the sparse motion-consistency loss
#
# A config sets NAME, VIDEO, HEIGHT, WIDTH, INV_SEED, POINTS, PROMPTS, SEED, NOISE_PRIOR, LOSS_WEIGHT and optionally
#   GUIDANCE_ARGS (array)  extra build_guidance.py options, e.g. (--dense) or (--point_rounding nearest)
# Environment:
#   BASELINE=1             also generate without motion guidance (same seed and initial noise)
#   DETERMINISTIC=1        deterministic CUDA kernels in the guidance backward pass (slower; see README)
#   MODEL, WORK_DIR, STAGES, CUDA_VISIBLE_DEVICES
set -e
cd "$(dirname "$0")"
CONFIG=${1:?usage: bash run_s2v2v.sh <config.sh>}
source "$CONFIG"

MODEL=${MODEL:-../pretrained/zeroscope_v2_576w}
WORK_DIR=${WORK_DIR:-outputs/${NAME}}
GUIDANCE_NAME=${GUIDANCE_NAME:-sparse}
STAGES=${STAGES:-"1 2 3"}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

if [[ " $STAGES " == *" 1 "* ]]; then
  python preprocess/prepare_reference.py --model "$MODEL" --video "$VIDEO" --work_dir "$WORK_DIR" \
    --height "$HEIGHT" --width "$WIDTH" --seed "$INV_SEED"
fi

if [[ " $STAGES " == *" 2 "* ]]; then
  python preprocess/build_guidance.py --work_dir "$WORK_DIR" --points "$POINTS" --name "$GUIDANCE_NAME" \
    --blocks mid_block up_blocks.1 up_blocks.2 --sparse_range 1 --after_track_format l1norm --temperature 10.0 \
    "${GUIDANCE_ARGS[@]}"
fi

if [[ " $STAGES " == *" 3 "* ]]; then
  for PROMPT in "${PROMPTS[@]}"; do
    python inference/generate.py --model "$MODEL" --work_dir "$WORK_DIR" --prompt "$PROMPT" --seed "$SEED" \
      --noise_prior "$NOISE_PRIOR" --guidance "$WORK_DIR/guidance/${GUIDANCE_NAME}.pt" \
      --loss_weight "$LOSS_WEIGHT" --guidance_steps 0 30 --local_range 16 --height "$HEIGHT" --width "$WIDTH" \
      ${DETERMINISTIC:+--deterministic}
    if [[ -n "$BASELINE" ]]; then
      python inference/generate.py --model "$MODEL" --work_dir "$WORK_DIR" --prompt "$PROMPT" --seed "$SEED" \
        --noise_prior "$NOISE_PRIOR" --height "$HEIGHT" --width "$WIDTH"
    fi
  done
fi
