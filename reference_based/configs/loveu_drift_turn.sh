# LOVEU-TGVE-2023 (DAVIS) "drift-turn" -> "A truck drifts on a muddy off-road track, sepia-toned."
# The clip is DAVIS_480p/480p_videos/drift-turn.mp4 of the LOVEU-TGVE-2023 data
# (https://github.com/showlab/loveu-tgve-2023): 32 frames at 480x480, of which the first 16 are used, resized to 384x384.
NAME=loveu_drift_turn
VIDEO=data/loveu_tgve/DAVIS_480p/drift-turn.mp4
HEIGHT=384
WIDTH=384
INV_SEED=8551187                               # seeds the VAE posterior sample of stage 1

# Sparse points: the front of the car in frames 0..14, (x, y) on the 48x48 latent grid (preprocess/pick_points.py).
POINTS="[(10, 21), (9, 21), (8, 21), (7, 21), (5, 22), (4, 22), (2, 21), (1, 21), (0, 21), (0, 21), (0, 22), (0, 22), (0, 22), (0, 22), (0, 18)]"

PROMPTS=("A truck drifts on a muddy off-road track, sepia-toned.")
# Other prompts of this clip in LOVEU-TGVE:
# PROMPTS=("A car drifts on a racetrack, neon lights." "A tuk tuk drifts on a racetrack." "A car drifts on a snowy road.")
SEED=8551187
NOISE_PRIOR=1.0                                # z_T is the inverted noise of the clip, no fresh noise
LOSS_WEIGHT=10000.0
GUIDANCE_ARGS=(--point_rounding nearest)       # a point's cell on each feature map: the nearest one
