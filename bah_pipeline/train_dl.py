"""
Track 1: Train the Conv1D + Transformer deep learning model.
Includes data augmentation, cosine annealing LR, and early stopping.
"""
import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score

from model import Conv1DTransformerNet, ExoplanetDataset
from preprocessing import apply_augmentations
from config import (
    DEVICE, DL_EPOCHS, DL_BATCH_SIZE, DL_LEARNING_RATE,
    DL_WEIGHT_DECAY, DL_DROPOUT, DL_PATIENCE, VAL_SPLIT, RANDOM_SEED,
    AUG_NOISE_PROB, AUG_NOISE_STD, AUG_SHIFT_PROB, AUG_SCALE_PROB,
    AUG_MASK_PROB, AUG_MASK_RATIO, OUTPUT_DIR
)


def augment_fn(flux):
    """Augmentation function passed to the Dataset."""
    return apply_augmentations(
        flux,
        noise_prob=AUG_NOISE_PROB, noise_std=AUG_NOISE_STD,
        shift_prob=AUG_SHIFT_PROB, scale_prob=AUG_SCALE_PROB,
        mask_prob=AUG_MASK_PROB, mask_ratio=AUG_MASK_RATIO
    )


def train(dataset_path, epochs=DL_EPOCHS, batch_size=DL_BATCH_SIZE,
          lr=DL_LEARNING_RATE, device=DEVICE):
    print(f"\n{'='*60}")
    print(f"TRACK 1 - Conv1D + Transformer Training")
    print(f"{'='*60}")
    print(f"Device       : {device}")
    print(f"Dataset      : {dataset_path}")
    print(f"Epochs       : {epochs}")
    print(f"Batch Size   : {batch_size}")
    print(f"LR           : {lr}")
    print(f"Augmentation : ON")
    print(f"{'='*60}\n")

    if not os.path.exists(dataset_path):
        print(f"[ERROR] Dataset not found: {dataset_path}")
        print(f"[INFO] Run download_data.py first.")
        return None

    # Datasets: training with augmentation, validation without
    train_dataset = ExoplanetDataset(dataset_path, augment_fn=augment_fn)
    val_dataset = ExoplanetDataset(dataset_path, augment_fn=None)

    torch.manual_seed(RANDOM_SEED)
    val_size = max(1, int(len(train_dataset) * VAL_SPLIT))
    train_size = len(train_dataset) - val_size

    train_indices, val_indices = random_split(
        range(len(train_dataset)), [train_size, val_size],
        generator=torch.Generator().manual_seed(RANDOM_SEED)
    )

    train_subset = torch.utils.data.Subset(train_dataset, train_indices)
    val_subset = torch.utils.data.Subset(val_dataset, val_indices)

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)

    model = Conv1DTransformerNet(dropout_rate=DL_DROPOUT).to(device)
    
    # Calculate class weights for imbalanced dataset
    train_targets = [train_dataset.y[i] for i in train_indices]
    n_neg = sum(1 for t in train_targets if t == 0)
    n_pos = sum(1 for t in train_targets if t == 1)
    weight_neg = len(train_targets) / (2.0 * n_neg) if n_neg > 0 else 1.0
    weight_pos = len(train_targets) / (2.0 * n_pos) if n_pos > 0 else 1.0
    class_weights = torch.tensor([weight_neg, weight_pos], dtype=torch.float32).to(device)
    
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)

    # Early stopping
    best_val_acc = 0.0
    patience_counter = 0
    best_state = None

    for epoch in range(1, epochs + 1):
        # --- Train ---
        model.train()
        total_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * X_batch.size(0)

        train_loss = total_loss / train_size

        # --- Validate ---
        model.eval()
        val_preds, val_targets, val_probs = [], [], []
        with torch.no_grad():
            for X_val, y_val in val_loader:
                X_val = X_val.to(device)
                outputs = model(X_val)
                probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
                preds = torch.argmax(outputs, dim=1).cpu().numpy()
                val_preds.extend(preds)
                val_targets.extend(y_val.numpy())
                val_probs.extend(probs)

        val_acc = accuracy_score(val_targets, val_preds)
        scheduler.step(val_acc)
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch:02d}/{epochs:02d} | Loss: {train_loss:.4f} | "
              f"Val Acc: {val_acc*100:.2f}% | LR: {current_lr:.6f}")

        # Early stopping check
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            best_state = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= DL_PATIENCE:
                print(f"\n[EARLY STOP] No improvement for {DL_PATIENCE} epochs.")
                break

    # Load best model
    if best_state is not None:
        model.load_state_dict(best_state)

    # --- Final Metrics ---
    model.eval()
    val_preds, val_targets, val_probs = [], [], []
    with torch.no_grad():
        for X_val, y_val in val_loader:
            X_val = X_val.to(device)
            outputs = model(X_val)
            probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            val_preds.extend(preds)
            val_targets.extend(y_val.numpy())
            val_probs.extend(probs)

    precision, recall, f1, _ = precision_recall_fscore_support(
        val_targets, val_preds, average='binary', zero_division=0
    )
    cm = confusion_matrix(val_targets, val_preds)
    try:
        auc = roc_auc_score(val_targets, val_probs)
    except ValueError:
        auc = 0.0

    print(f"\n{'='*60}")
    print(f"TRACK 1 - FINAL RESULTS")
    print(f"{'='*60}")
    print(f"Best Val Accuracy : {best_val_acc*100:.2f}%")
    print(f"Precision         : {precision:.4f}")
    print(f"Recall            : {recall:.4f}")
    print(f"F1 Score          : {f1:.4f}")
    print(f"AUC-ROC           : {auc:.4f}")
    print(f"Confusion Matrix  :\n{cm}")
    print(f"{'='*60}")

    # Save model
    save_path = os.path.join(OUTPUT_DIR, "track1_conv_transformer.pth")
    torch.save(model.state_dict(), save_path)
    print(f"[SAVED] Model -> {save_path}")

    # Save val probabilities for ensemble
    probs_path = os.path.join(OUTPUT_DIR, "track1_val_probs.npz")
    np.savez(probs_path,
             probs=np.array(val_probs),
             targets=np.array(val_targets),
             preds=np.array(val_preds))
    print(f"[SAVED] Val probabilities -> {probs_path}")

    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BAH Pipeline - Track 1 DL Training")
    parser.add_argument("--dataset", type=str, default="data/bah_dataset_2048.npz")
    parser.add_argument("--epochs", type=int, default=DL_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=DL_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DL_LEARNING_RATE)
    args = parser.parse_args()

    train(args.dataset, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
