"""Fixed settings of Posture-Progress Time (PPT), as used for every result in the paper.

The values are those of the research configuration used for the paper (the temporal coordinate and the training
settings of the weight network). Changing them gives a different method from the one evaluated in the paper.
"""

# --- skeleton preprocessing (COCO-17 joints; Supplementary Section S1.1)
SCORE_THRESHOLD = 0.3          # joints with a lower confidence are treated as missing
MAX_GAP_SECONDS = 0.2          # gaps up to round(0.2 * fps) frames are interpolated and count as observed
SMOOTH_WINDOW_FRAMES = 3       # centred moving average on native frames
MIN_COVERAGE = 0.9             # skeleton frames / expected frames below this -> uniform sampling for the whole trial
PARTS = {                      # feature = joint positions minus the reference point, divided by the median torso length
    "trunk": {"joints": [5, 6, 11, 12], "reference": "mid_hip"},
    "left_arm": {"joints": [7, 9], "reference": 5},
    "right_arm": {"joints": [8, 10], "reference": 6},
    "left_leg": {"joints": [13, 15], "reference": 11},
    "right_leg": {"joints": [14, 16], "reference": 12},
}

# --- temporal grid and coordinate (Section 3)
L = 128                        # grid points on t/T in [0, 1]
EPS_FRAC = 1e-3                # increment floor: epsilon * mean posture speed
N_FRAMES = 16                  # frames per trial; levels u_k = (k + 0.5) / N

# --- coarse boundary points used to split holds (Supplementary Section S1.2)
COARSE_PROMINENCE_FRAC = 0.10  # of (P95 - P5) of the first principal-component projection
COARSE_MIN_SPACING_FRAC = 0.10 # of the trial length, also from the ends
COARSE_MAX_INTERNAL = 2
COARSE_FLAT_RANGE = 1.0e-6

# --- holds (Supplementary Section S1.2)
HOLD_SPEED_FRAC = 0.05         # slow: posture speed below 5 % of the median over observed intervals
HOLD_MIN_DURATION_FRAC = 0.05  # a hold has at least 0.05 (L - 1) consecutive slow intervals
HOLD_ZERO_SPEED_TOL = 1.0e-12  # a numerically zero speed counts as slow

# --- weight network and training (Section 3.3)
C_MAX = 4.0                    # weights in [1/4, 4]
M_CANON = 32                   # canonical postures for the encoder
Z_DIM = 16
N_FREQ = 8
BETA = 0.01                    # KL weight
LAMBDA = 0.05                  # path-length regularization weight
WARP_K = 8                     # segments of the training-time time warp
WARP_SD = 0.0                  # PPT is trained without time warp (sigma = 0); the warp code is kept for exact reproduction
STEPS, BATCH, LR, CLIP, THREADS = 3000, 256, 1e-3, 1.0, 8
SEEDS = (20261121, 20261122, 20261123)
