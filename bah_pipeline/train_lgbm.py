"""
Track 2: Train LightGBM on Lomb-Scargle extracted features.
Includes stratified K-fold cross-validation and feature importance.
"""
import os
import argparse
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, roc_auc_score)
import joblib

from config import LGBM_PARAMS, LGBM_CV_FOLDS, RANDOM_SEED, OUTPUT_DIR


FEATURE_COLS = None  # Auto-detected (all columns except kepid and label)


def train_lgbm(features_csv, cv_folds=LGBM_CV_FOLDS):
    print(f"\n{'='*60}")
    print(f"TRACK 2 - LightGBM Training (Lomb-Scargle Features)")
    print(f"{'='*60}")
    print(f"Features CSV : {features_csv}")
    print(f"CV Folds     : {cv_folds}")
    print(f"{'='*60}\n")

    if not os.path.exists(features_csv):
        print(f"[ERROR] Features file not found: {features_csv}")
        print(f"[INFO] Run feature_extractor.py first.")
        return None

    df = pd.read_csv(features_csv)
    print(f"Loaded {len(df)} stars with {len(df.columns)-2} features.\n")

    # Separate features and labels
    feature_cols = [c for c in df.columns if c not in ("kepid", "label")]
    X = df[feature_cols].values.astype(np.float32)
    y = df["label"].values.astype(np.int64)
    kepids = df["kepid"].values

    # Replace NaN/Inf with 0
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    print(f"Feature matrix : {X.shape}")
    print(f"Class distribution -> Planet(1): {np.sum(y==1)}, Non-Planet(0): {np.sum(y==0)}\n")

    # Stratified K-Fold Cross Validation
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_SEED)

    fold_metrics = []
    all_val_probs = np.zeros(len(y))
    all_val_preds = np.zeros(len(y), dtype=int)
    best_model = None
    best_auc = 0.0
    feature_importances = np.zeros(len(feature_cols))

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

        params = LGBM_PARAMS.copy()
        n_estimators = params.pop("n_estimators", 500)
        early_stopping = params.pop("early_stopping_rounds", 30)

        model = lgb.train(
            params,
            train_data,
            num_boost_round=n_estimators,
            valid_sets=[val_data],
            callbacks=[
                lgb.early_stopping(stopping_rounds=early_stopping, verbose=False),
                lgb.log_evaluation(period=0)
            ]
        )

        val_probs = model.predict(X_val)
        val_preds = (val_probs >= 0.5).astype(int)

        acc = accuracy_score(y_val, val_preds)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_val, val_preds, average='binary', zero_division=0
        )
        try:
            auc = roc_auc_score(y_val, val_probs)
        except ValueError:
            auc = 0.0

        fold_metrics.append({"fold": fold, "acc": acc, "precision": precision,
                             "recall": recall, "f1": f1, "auc": auc})
        print(f"Fold {fold}/{cv_folds} | Acc: {acc*100:.2f}% | F1: {f1:.4f} | AUC: {auc:.4f}")

        all_val_probs[val_idx] = val_probs
        all_val_preds[val_idx] = val_preds
        feature_importances += model.feature_importance(importance_type='gain')

        if auc > best_auc:
            best_auc = auc
            best_model = model

    # Average metrics
    avg = {k: np.mean([m[k] for m in fold_metrics]) for k in ["acc", "precision", "recall", "f1", "auc"]}

    print(f"\n{'='*60}")
    print(f"TRACK 2 - CROSS-VALIDATION RESULTS ({cv_folds}-Fold)")
    print(f"{'='*60}")
    print(f"Avg Accuracy  : {avg['acc']*100:.2f}%")
    print(f"Avg Precision : {avg['precision']:.4f}")
    print(f"Avg Recall    : {avg['recall']:.4f}")
    print(f"Avg F1 Score  : {avg['f1']:.4f}")
    print(f"Avg AUC-ROC   : {avg['auc']:.4f}")
    cm = confusion_matrix(y, all_val_preds)
    print(f"Overall Confusion Matrix:\n{cm}")

    # Feature importance
    feature_importances /= cv_folds
    importance_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": feature_importances
    }).sort_values("importance", ascending=False)

    print(f"\nTop 10 Features:")
    print(importance_df.head(10).to_string(index=False))
    print(f"{'='*60}")

    # Save model and probabilities
    model_path = os.path.join(OUTPUT_DIR, "track2_lightgbm.txt")
    best_model.save_model(model_path)
    print(f"[SAVED] Model -> {model_path}")

    probs_path = os.path.join(OUTPUT_DIR, "track2_val_probs.npz")
    np.savez(probs_path, probs=all_val_probs, targets=y, preds=all_val_preds, kepids=kepids)
    print(f"[SAVED] Val probabilities -> {probs_path}")

    importance_path = os.path.join(OUTPUT_DIR, "feature_importance.csv")
    importance_df.to_csv(importance_path, index=False)
    print(f"[SAVED] Feature importance -> {importance_path}")

    return best_model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BAH Pipeline - Track 2 LightGBM Training")
    parser.add_argument("--features_csv", type=str, default="data/bah_features.csv")
    parser.add_argument("--cv_folds", type=int, default=LGBM_CV_FOLDS)
    args = parser.parse_args()

    train_lgbm(args.features_csv, cv_folds=args.cv_folds)
