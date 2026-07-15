import torch
import torch.nn as nn
import pandas as pd
from pathlib import Path
from src import config
from src import utils
from src.model import LSTMAutoencoder


def train_model(train_loader, val_loader, save_path=None):
    if save_path is None:
        save_path = f"{config.MODEL_DIR}/lstm_autoencoder.pt"
    save_path = Path(save_path)

    utils.ensure_dirs(save_path.parent, Path(config.LOGS_DIR))

    model = LSTMAutoencoder(
        input_dim=config.INPUT_DIM,
        hidden_dim=config.HIDDEN_DIM,
        num_layers=config.NUM_LAYERS,
        dropout=config.DROPOUT,
    ).to(config.DEVICE)

    criterion = nn.SmoothL1Loss(beta=0.5)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
        min_lr=1e-5,
    )

    best_val_loss = float("inf")
    patience_counter = 0
    train_losses, val_losses = [], []
    best_epoch = 0
    best_train_loss = float("inf")

    for epoch in range(config.EPOCHS):
        # ---- Training ----
        model.train()
        train_loss = 0
        for x, y in train_loader:
            x, y = x.to(config.DEVICE), y.to(config.DEVICE)
            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_NORM)
            optimizer.step()
            train_loss += loss.item() * x.size(0)
        train_loss /= len(train_loader.dataset)

        # ---- Validation ----
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(config.DEVICE), y.to(config.DEVICE)
                output = model(x)
                loss = criterion(output, y)
                val_loss += loss.item() * x.size(0)
        val_loss /= len(val_loader.dataset)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        scheduler.step(val_loss)

        print(
            f"Epoch {epoch+1}/{config.EPOCHS} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | LR: {optimizer.param_groups[0]['lr']:.6e}"
        )

        # ---- Early stopping ----
        if val_loss < (best_val_loss - config.EARLY_STOPPING_MIN_DELTA):
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), save_path)
            best_epoch = epoch + 1
            best_train_loss = train_loss
        else:
            patience_counter += 1
            if patience_counter >= config.EARLY_STOPPING_PATIENCE:
                print("Early stopping triggered.")
                break

    history = pd.DataFrame({"epoch": list(range(1, len(train_losses) + 1)), "train_loss": train_losses, "val_loss": val_losses})
    history.to_csv(config.TRAIN_HISTORY_CSV, index=False)
    history.to_json(config.TRAIN_HISTORY_PATH, orient="records", indent=2)
    torch.save(
        {
            "best_epoch": best_epoch,
            "best_train_loss": best_train_loss,
            "best_val_loss": best_val_loss,
            "train_losses": train_losses,
            "val_losses": val_losses,
            "model_path": str(save_path),
        },
        Path(config.LOGS_DIR) / "training_summary.pt",
    )

    model.load_state_dict(torch.load(save_path, map_location=config.DEVICE))
    return model, train_losses, val_losses
