"""
Central configuration for BAH Exoplanet Detection Pipeline.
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
DATASET_NPZ = os.path.join(DATA_DIR, "bah_dataset_2048.npz")
FEATURES_CSV = os.path.join(DATA_DIR, "bah_features.csv")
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
TARGET_LENGTH = 2048
NUM_CLASSES = 2
VAL_SPLIT = 0.2
RANDOM_SEED = 42

# ============================================================
# PREPROCESSING
# ============================================================
SAVGOL_WINDOW = 101
SAVGOL_POLY = 3
SIGMA_CLIP_THRESHOLD = 5.0

# ============================================================
# LOMB-SCARGLE (Track 2)
# ============================================================
LS_MIN_PERIOD = 0.5
LS_MAX_PERIOD = 30.0
LS_SAMPLES_PER_PEAK = 5

# ============================================================
# DEEP LEARNING (Track 1)
# ============================================================
DL_EPOCHS = 50
DL_BATCH_SIZE = 16
DL_LEARNING_RATE = 2e-4
DL_WEIGHT_DECAY = 1e-4
DL_DROPOUT = 0.2
DL_NHEAD = 4
DL_TRANSFORMER_LAYERS = 2
DL_FF_DIM = 128
DL_PATIENCE = 15

AUG_NOISE_PROB = 0.2
AUG_NOISE_STD = 0.02
AUG_SHIFT_PROB = 0.2
AUG_SCALE_PROB = 0.1
AUG_MASK_PROB = 0.1
AUG_MASK_RATIO = 0.02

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
ENSEMBLE_DL_WEIGHT = 0.4
ENSEMBLE_LGBM_WEIGHT = 0.6
