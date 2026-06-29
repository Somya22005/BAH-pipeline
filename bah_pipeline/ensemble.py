"""
Ensemble: combines Track 1 (Conv1D + Transformer) and Track 2 (LightGBM)
for maximum accuracy via weighted probability averaging.
Also finds the optimal weight combination on validation data.
"""
import os
import argparse
import numpy as np
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, roc_auc_score)
from config import OUTPUT_DIR, ENSEMBLE_DL_WEIGHT, ENSEMBLE_LGBM_WEIGHT


def find_optimal_weights(dl_probs, lgbm_probs, targets, steps=101):
    """
    Search for the optimal ensemble weight that maximizes accuracy.
    """
    best_acc = 0.0
    best_w = 0.5
    for w_dl in np.linspace(0, 1, steps):
        w_lgbm = 1.0 - w_dl
        combined = w_dl * dl_probs + w_lgbm * lgbm_probs
        preds = (combined >= 0.5).astype(int)
        acc = accuracy_score(targets, preds)
        if acc > best_acc:
            best_acc = acc
            best_w = w_dl
    return best_w, 1.0 - best_w, best_acc


def ensemble(dl_probs_path=None, lgbm_probs_path=None, auto_weight=True):
    """
    Combine predictions from both tracks.
    """
    dl_path = dl_probs_path or os.path.join(OUTPUT_DIR, "track1_val_probs.npz")
    lgbm_path = lgbm_probs_path or os.path.join(OUTPUT_DIR, "track2_val_probs.npz")

    print(f"\n{'='*60}")
    print(f"ENSEMBLE - Combining Track 1 + Track 2")
    print(f"{'='*60}")

    # Check which tracks are available
    has_dl = os.path.exists(dl_path)
    has_lgbm = os.path.exists(lgbm_path)

    if not has_dl and not has_lgbm:
        print("[ERROR] No model predictions found. Train at least one track first.")
        return

    if has_dl and not has_lgbm:
        print("[INFO] Only Track 1 (DL) available. Using DL predictions only.")
        data = np.load(dl_path)
        probs, targets = data["probs"], data["targets"]
        preds = (probs >= 0.5).astype(int)
        _print_metrics(targets, preds, probs, "Track 1 Only")
        return

    if has_lgbm and not has_dl:
        print("[INFO] Only Track 2 (LightGBM) available. Using LightGBM predictions only.")
        data = np.load(lgbm_path)
        probs, targets = data["probs"], data["targets"]
        preds = (probs >= 0.5).astype(int)
        _print_metrics(targets, preds, probs, "Track 2 Only")
        return

    # Both tracks available - ENSEMBLE
    dl_data = np.load(dl_path)
    lgbm_data = np.load(lgbm_path)

    dl_probs = dl_data["probs"]
    dl_targets = dl_data["targets"]
    lgbm_probs = lgbm_data["probs"]
    lgbm_targets = lgbm_data["targets"]

    # Align by matching validation indices
    # If val sets differ in size, use the minimum
    min_len = min(len(dl_probs), len(lgbm_probs))
    dl_probs = dl_probs[:min_len]
    lgbm_probs = lgbm_probs[:min_len]
    targets = dl_targets[:min_len]

    print(f"Track 1 (DL) predictions     : {len(dl_probs)}")
    print(f"Track 2 (LightGBM) predictions: {len(lgbm_probs)}")

    # Individual track metrics
    dl_preds = (dl_probs >= 0.5).astype(int)
    lgbm_preds = (lgbm_probs >= 0.5).astype(int)
    _print_metrics(targets, dl_preds, dl_probs, "Track 1 (Conv1D+Transformer)")
    _print_metrics(targets, lgbm_preds, lgbm_probs, "Track 2 (LightGBM)")

    # Find optimal weights
    if auto_weight:
        w_dl, w_lgbm, best_acc = find_optimal_weights(dl_probs, lgbm_probs, targets)
        print(f"\n[AUTO] Optimal weights found: DL={w_dl:.2f}, LightGBM={w_lgbm:.2f} (Acc={best_acc*100:.2f}%)")
    else:
        w_dl, w_lgbm = ENSEMBLE_DL_WEIGHT, ENSEMBLE_LGBM_WEIGHT
        print(f"\n[FIXED] Using weights: DL={w_dl:.2f}, LightGBM={w_lgbm:.2f}")

    # Ensemble prediction
    ensemble_probs = w_dl * dl_probs + w_lgbm * lgbm_probs
    ensemble_preds = (ensemble_probs >= 0.5).astype(int)

    _print_metrics(targets, ensemble_preds, ensemble_probs,
                   f"ENSEMBLE (DL={w_dl:.2f} + LGBM={w_lgbm:.2f})")

    # Save ensemble results
    save_path = os.path.join(OUTPUT_DIR, "ensemble_results.npz")
    np.savez(save_path,
             probs=ensemble_probs, targets=targets, preds=ensemble_preds,
             w_dl=w_dl, w_lgbm=w_lgbm)
    print(f"[SAVED] Ensemble results -> {save_path}")


def _print_metrics(targets, preds, probs, title):
    acc = accuracy_score(targets, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        targets, preds, average='binary', zero_division=0
    )
    cm = confusion_matrix(targets, preds)
    try:
        auc = roc_auc_score(targets, probs)
    except ValueError:
        auc = 0.0

    print(f"\n--- {title} ---")
    print(f"  Accuracy  : {acc*100:.2f}%")
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"  AUC-ROC   : {auc:.4f}")
    print(f"  Confusion Matrix:\n{cm}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BAH Pipeline - Ensemble")
    parser.add_argument("--auto_weight", action="store_true", default=True,
                        help="Automatically find optimal ensemble weights")
    args = parser.parse_args()
    ensemble(auto_weight=args.auto_weight)
