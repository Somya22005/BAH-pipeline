"""
Inference pipeline: predict whether a new star has an exoplanet.
Uses both tracks (if available) and ensembles the result.
"""
import os
import sys
import argparse
import numpy as np
import torch
import lightgbm as lgb

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from model import Conv1DTransformerNet
from preprocessing import preprocess_lightcurve
from feature_extractor import extract_features_single
from config import DEVICE, OUTPUT_DIR, ENSEMBLE_DL_WEIGHT, ENSEMBLE_LGBM_WEIGHT


def predict_single(time, flux, kepid=0, dl_model_path=None, lgbm_model_path=None, device=DEVICE):
    """
    Run inference on a single star's raw light curve.
    Returns prediction (0=Non-Planet, 1=Planet), probability, and per-track details.
    """
    dl_path = dl_model_path or os.path.join(OUTPUT_DIR, "track1_conv_transformer.pth")
    lgbm_path = lgbm_model_path or os.path.join(OUTPUT_DIR, "track2_lightgbm.txt")

    results = {"kepid": kepid}
    track_probs = []
    track_weights = []

    # --- Track 1: Deep Learning ---
    if os.path.exists(dl_path):
        resampled, t_clean, f_clean = preprocess_lightcurve(time, flux)
        if resampled is not None:
            model = Conv1DTransformerNet().to(device)
            model.load_state_dict(torch.load(dl_path, map_location=device, weights_only=True))
            model.eval()

            x = torch.tensor(resampled, dtype=torch.float32).unsqueeze(0).unsqueeze(-1).to(device)
            with torch.no_grad():
                logits = model(x)
                prob = torch.softmax(logits, dim=1)[0, 1].item()

            results["track1_prob"] = prob
            results["track1_pred"] = "PLANET" if prob >= 0.5 else "NON-PLANET"
            track_probs.append(prob)
            track_weights.append(ENSEMBLE_DL_WEIGHT)
        else:
            results["track1_prob"] = None
            results["track1_pred"] = "FAILED (preprocessing)"
    else:
        results["track1_prob"] = None
        results["track1_pred"] = "MODEL NOT FOUND"

    # --- Track 2: LightGBM ---
    if os.path.exists(lgbm_path):
        _, t_clean, f_clean = preprocess_lightcurve(time, flux)
        if t_clean is not None:
            feats = extract_features_single(t_clean, f_clean, kepid)
            if feats is not None:
                model_lgbm = lgb.Booster(model_file=lgbm_path)
                feature_names = model_lgbm.feature_name()
                X = np.array([[feats.get(f, 0.0) for f in feature_names]], dtype=np.float32)
                X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
                prob = model_lgbm.predict(X)[0]

                results["track2_prob"] = prob
                results["track2_pred"] = "PLANET" if prob >= 0.5 else "NON-PLANET"
                track_probs.append(prob)
                track_weights.append(ENSEMBLE_LGBM_WEIGHT)
            else:
                results["track2_prob"] = None
                results["track2_pred"] = "FAILED (feature extraction)"
        else:
            results["track2_prob"] = None
            results["track2_pred"] = "FAILED (preprocessing)"
    else:
        results["track2_prob"] = None
        results["track2_pred"] = "MODEL NOT FOUND"

    # --- Ensemble ---
    if len(track_probs) > 0:
        weights = np.array(track_weights)
        weights /= weights.sum()
        ensemble_prob = float(np.dot(weights, track_probs))
        results["ensemble_prob"] = ensemble_prob
        results["ensemble_pred"] = "PLANET" if ensemble_prob >= 0.5 else "NON-PLANET"
        results["confidence"] = f"{max(ensemble_prob, 1 - ensemble_prob) * 100:.1f}%"
    else:
        results["ensemble_prob"] = None
        results["ensemble_pred"] = "FAILED"
        results["confidence"] = "N/A"

    return results


def predict_from_file(npz_path, kepid=0, device=DEVICE):
    """Load a .npz light curve file and run prediction."""
    data = np.load(npz_path)

    if "time" in data and "flux" in data:
        time, flux = data["time"], data["flux"]
    else:
        print(f"[ERROR] Expected 'time' and 'flux' arrays in {npz_path}")
        return None

    return predict_single(time, flux, kepid=kepid, device=device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BAH Pipeline - Predict on New Star")
    parser.add_argument("--input", type=str, required=True,
                        help="Path to .npz file with 'time' and 'flux' arrays")
    parser.add_argument("--kepid", type=int, default=0, help="Kepler ID (optional)")
    args = parser.parse_args()

    result = predict_from_file(args.input, kepid=args.kepid)

    if result:
        print(f"\n{'='*60}")
        print(f"PREDICTION RESULT - KIC {result['kepid']}")
        print(f"{'='*60}")
        print(f"Track 1 (DL)       : {result['track1_pred']}  (p={result['track1_prob']})")
        print(f"Track 2 (LightGBM) : {result['track2_pred']}  (p={result['track2_prob']})")
        print(f"{'='*60}")
        print(f"ENSEMBLE VERDICT   : {result['ensemble_pred']}")
        print(f"Confidence         : {result['confidence']}")
        print(f"{'='*60}")
