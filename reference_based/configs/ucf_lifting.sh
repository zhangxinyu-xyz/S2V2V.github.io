# UCF-Sports "Lifting" -> "A panda is lifting weights in a garden."
NAME=ucf_lifting
VIDEO=data/ucf_sports/Lifting/lifting.mp4      # 16 frames, 384x384, 8 fps
HEIGHT=384
WIDTH=384
INV_SEED=8551187                               # seeds the VAE posterior sample of stage 1

# Sparse points: the clicked point in frames 0..14, (x, y) on the 48x48 latent grid (preprocess/pick_points.py).
# The end of the barbell:
POINTS="[(11, 36), (11, 34), (12, 32), (12, 30), (12, 28), (12, 25), (12, 22), (12, 19), (12, 19), (12, 20), (13, 21), (12, 21), (13, 22), (13, 22), (13, 22)]"
# Other tracks on the same clip (head, upper body, lower body):
#POINTS="[(23, 23), (23, 21), (23, 19), (24, 17), (23, 16), (23, 16), (24, 18), (23, 21), (23, 25), (24, 27), (23, 27), (24, 27), (24, 27), (24, 27), (24, 27)]"
#POINTS="[(23, 29), (23, 27), (23, 27), (23, 24), (23, 22), (23, 21), (23, 24), (23, 28), (23, 32), (24, 34), (24, 34), (24, 34), (24, 34), (24, 34), (24, 33)]"
#POINTS="[(23, 32), (23, 32), (23, 33), (23, 32), (23, 30), (23, 30), (23, 31), (23, 36), (23, 38), (23, 39), (23, 39), (24, 39), (24, 39), (24, 39), (24, 39)]"
# Several tracks at once: POINTS="[[...track 1...], [...track 2...]]"

PROMPTS=("A panda is lifting weights in a garden.")
SEED=1699276
NOISE_PRIOR=0.9                                # weight of the inverted noise in the initial latent z_T
LOSS_WEIGHT=10000.0
