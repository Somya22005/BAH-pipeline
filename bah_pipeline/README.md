# BAH Pipeline — Exoplanet Detection
# Bharatiya Antariksh Hackathon - Problem Statement 7

## Pipeline Architecture

```
                         ┌─────────────────────┐
                         │  Raw Kepler Data     │
                         │  (Lightkurve API)    │
                         └────────┬────────────┘
                                  │
                         ┌────────▼────────────┐
                         │  download_data.py    │
                         │  Parallel Download   │
                         │  + Preprocessing     │
                         └───┬─────────────┬───┘
                             │             │
                    ┌────────▼──┐    ┌─────▼────────┐
                    │ Resampled │    │ Clean Time   │
                    │ (2048,1)  │    │ Series .npz  │
                    │ .npz      │    │ per star     │
                    └────┬──────┘    └──────┬───────┘
                         │                  │
              ┌──────────▼──────┐   ┌───────▼──────────┐
              │ TRACK 1 (DL)    │   │ TRACK 2 (ML)     │
              │ train_dl.py     │   │ feature_extractor │
              │                 │   │ + train_lgbm.py   │
              │ Conv1D(32)      │   │                   │
              │ Conv1D(64)      │   │ Lomb-Scargle      │
              │ + SE Attention  │   │ (~0.05 sec/star)  │
              │ Transformer x2  │   │ 30 Domain Features│
              │ GAP → Dense(2)  │   │ LightGBM 5-Fold   │
              └────────┬────────┘   └────────┬──────────┘
                       │                     │
                       └──────┐    ┌─────────┘
                              │    │
                       ┌──────▼────▼─────┐
                       │  ensemble.py     │
                       │  Auto-Weighted   │
                       │  Probability Avg │
                       └───────┬──────────┘
                               │
                       ┌───────▼──────────┐
                       │  predict.py      │
                       │  Any new star    │
                       └──────────────────┘
```

## Files

| File | Purpose |
|------|---------|
| `config.py` | Central hyperparameters and paths |
| `preprocessing.py` | Cleaning, normalization, resampling, augmentation |
| `download_data.py` | Parallel data download from NASA (5 to 10,000 stars) |
| `feature_extractor.py` | Lomb-Scargle features (120x faster than BLS) |
| `model.py` | Conv1D + Transformer + Squeeze-Excitation |
| `train_dl.py` | Track 1 training (augmentation, cosine LR, early stop) |
| `train_lgbm.py` | Track 2 training (stratified K-fold, feature importance) |
| `ensemble.py` | Auto-weighted ensemble of both tracks |
| `predict.py` | Inference on any new star |
| `run_pipeline.py` | One-command full pipeline runner |

## Usage

```bash
# Full pipeline (download + train both tracks + ensemble)
python bah_pipeline/run_pipeline.py --run_all --num_stars 100

# Step by step
python bah_pipeline/download_data.py --num_stars 500
python bah_pipeline/feature_extractor.py
python bah_pipeline/train_dl.py
python bah_pipeline/train_lgbm.py
python bah_pipeline/ensemble.py

# Predict on a new star
python bah_pipeline/predict.py --input data/raw/KIC_12345678.npz
```
