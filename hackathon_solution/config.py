"""
Central configuration for the Exoplanet Detection Hackathon Pipeline.
All hyperparameters, paths, and settings in one place.
"""
import os
import numpy as np
import torch

# ============================================================
# PATHS
# ============================================================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
CATALOG_PATH = os.path.join(DATA_DIR, "catalogs", "koi_catalog.csv")
RAW_DIR = os.path.join(DATA_DIR, "raw")
DATASET_NPZ = os.path.join(DATA_DIR, "dataset_2048.npz")
FEATURES_CSV = os.path.join(DATA_DIR, "features_dataset.csv")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# ============================================================
# DEVICE
# ============================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================
# DATA
# ============================================================
TARGET_LENGTH = 2048          # Resampled light curve length
NUM_CLASSES = 2               # Planet (1) vs Non-Planet (0)
VAL_SPLIT = 0.2              # Validation set fraction
RANDOM_SEED = 42

# ============================================================
# PREPROCESSING
# ============================================================
SAVGOL_WINDOW = 101           # Savitzky-Golay filter window
SAVGOL_POLY = 3               # Polynomial order
SIGMA_CLIP_THRESHOLD = 5.0    # Sigma clipping for outlier removal

# ============================================================
# LOMB-SCARGLE (Track 2 - Fast Period Detection)
# ============================================================
LS_MIN_PERIOD = 0.5           # days
LS_MAX_PERIOD = 30.0          # days
LS_SAMPLES_PER_PEAK = 5      # Frequency oversampling
LS_NUM_FEATURES = 30          # Number of engineered features

# ============================================================
# DEEP LEARNING (Track 1 - Conv1D + Transformer)
# ============================================================
DL_EPOCHS = 30
DL_BATCH_SIZE = 32
DL_LEARNING_RATE = 5e-4
DL_WEIGHT_DECAY = 1e-4
DL_DROPOUT = 0.15
DL_NHEAD = 4
DL_TRANSFORMER_LAYERS = 2
DL_FF_DIM = 128
DL_PATIENCE = 7               # Early stopping patience

# Data augmentation probabilities
AUG_NOISE_PROB = 0.5
AUG_NOISE_STD = 0.05
AUG_SHIFT_PROB = 0.3
AUG_SCALE_PROB = 0.3
AUG_MASK_PROB = 0.2
AUG_MASK_RATIO = 0.05         # Fraction of points to mask

# ============================================================
# LIGHTGBM (Track 2)
# ============================================================
LGBM_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "verbose": -1,
    "n_estimators": 500,
    "early_stopping_rounds": 30,
    "random_state": RANDOM_SEED,
}
LGBM_CV_FOLDS = 5

# ============================================================
# ENSEMBLE
# ============================================================
ENSEMBLE_DL_WEIGHT = 0.4      # Weight for DL model predictions
ENSEMBLE_LGBM_WEIGHT = 0.6    # Weight for LightGBM predictions

# ============================================================
# PERIOD GRID (shared)
# ============================================================
def make_period_grid(min_p=LS_MIN_PERIOD, max_p=LS_MAX_PERIOD, n_points=5000):
    fmin = 1.0 / max_p
    fmax = 1.0 / min_p
    freq_grid = np.linspace(fmin, fmax, n_points)
    return 1.0 / freq_grid[::-1]
