import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from model import TimeSeriesTransformer


def create_datasets(csv_path: str, seq_len: int = 30, split: float = 0.8):
    df = pd.read_csv(csv_path)
    values = df["value"].values.astype("float32")

    windows, targets = [], []
    for i in range(len(values) - seq_len):
        windows.append(values[i:i + seq_len])
        targets.append(values[i + seq_len])

    X_np = np.array(windows, dtype="float32")   
    y_np = np.array(targets, dtype="float32")   

    X = torch.from_numpy(X_np).unsqueeze(-1)    
    y = torch.from_numpy(y_np)              

    split_idx = int(len(X) * split)
    train_ds = TensorDataset(X[:split_idx], y[:split_idx])
    val_ds   = TensorDataset(X[split_idx:],   y[split_idx:])
    return train_ds, val_ds


def train(model, train_loader, val_loader, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    loss_function = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay, 
    )

    train_losses, val_losses = [], []
    best_val = float('inf')
    max_no_improve_epochs = args.max_no_improve_epochs
    no_improve_counter = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(xb)
            loss = loss_function(preds, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * xb.size(0)
        train_losses.append(epoch_loss / len(train_loader.dataset))

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                preds = model(xb)
                loss = loss_function(preds, yb)
                val_loss += loss.item() * xb.size(0)
        val_losses.append(val_loss / len(val_loader.dataset))

        print(
            f"Epoch {epoch:02d} – train MSE: {train_losses[-1]:.4f}, "
            f"val MSE: {val_losses[-1]:.4f}"
        )

        if val_losses[-1] < best_val - 1e-4:
            best_val = val_losses[-1]
            torch.save(model.state_dict(), "best_model.pt")
            no_improve_counter = 0
        else:
            no_improve_counter += 1
            if no_improve_counter >= max_no_improve_epochs:
                print(f"Early stopping happened at epoch {epoch}")
                break

    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label="train")
    plt.plot(val_losses, label="validation")
    plt.xlabel("epoch")
    plt.ylabel("MSE")
    plt.title("Training and validation MSE")
    plt.legend()
    plt.tight_layout()
    plt.savefig("mse.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data.csv")
    parser.add_argument("--seq_len", type=int, default=30)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=5e-4)          
    parser.add_argument("--weight_decay", type=float, default=1e-4)  
    parser.add_argument("--max_no_improve_epochs", type=int, default=5)        
    parser.add_argument("--d_model", type=int, default=64)        
    parser.add_argument("--num_layers", type=int, default=2)      
    args = parser.parse_args()

    train_ds, val_ds = create_datasets(args.data, args.seq_len)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch)

    model = TimeSeriesTransformer(
        d_model=args.d_model,
        num_layers=args.num_layers,
        dropout=0.2,
    )
    train(model, train_loader, val_loader, args)