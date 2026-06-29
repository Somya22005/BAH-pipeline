import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from torch.utils.data import DataLoader, random_split

from model import Conv1DTransformerNet, ExoplanetDataset

def train_and_evaluate(dataset_path, epochs=15, batch_size=16, lr=1e-3, device="cuda" if torch.cuda.is_available() else "cpu"):
    print(f"[INFO] Using device: {device}")
    if not os.path.exists(dataset_path):
        print(f"[ERROR] Dataset file not found at '{dataset_path}'. Please run download_scalable.py first.")
        return

    dataset = ExoplanetDataset(dataset_path)
    val_size = max(1, int(len(dataset) * 0.2))
    train_size = len(dataset) - val_size
    
    train_ds, val_ds = random_split(dataset, [train_size, val_size])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    
    model = Conv1DTransformerNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    
    print("\n--- Training Model ---")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * X_batch.size(0)
            
        train_loss = total_loss / train_size
        
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for X_val, y_val in val_loader:
                X_val = X_val.to(device)
                outputs = model(X_val)
                preds = torch.argmax(outputs, dim=1).cpu().numpy()
                val_preds.extend(preds)
                val_targets.extend(y_val.numpy())
                
        val_acc = accuracy_score(val_targets, val_preds)
        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} | Val Accuracy: {val_acc*100:.2f}%")

    print("\n--- Final Evaluation Metrics ---")
    precision, recall, f1, _ = precision_recall_fscore_support(val_targets, val_preds, average='binary', zero_division=0)
    cm = confusion_matrix(val_targets, val_preds)
    print(f"Accuracy : {val_acc*100:.2f}%")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)
    
    save_path = "outputs/conv1d_transformer.pth"
    os.makedirs("outputs", exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"\nModel checkpoint saved to {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Conv1D + Transformer Model on Exoplanet Data")
    parser.add_argument("--dataset", type=str, default="data/dataset_2048.npz", help="Path to preprocessed dataset")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    args = parser.parse_args()
    
    train_and_evaluate(args.dataset, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
