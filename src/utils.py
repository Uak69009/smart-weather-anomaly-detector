import os
import random
import numpy as np
import torch
import matplotlib.pyplot as plt


def set_seed(seed: int = 42):
    """Reproducibility ke liye seed fix karta hai."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dirs(*dirs):
    """Agar directory exist nahi karti to bana deta hai."""
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def plot_loss_curve(train_losses, val_losses, save_path=None):
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()


def plot_reconstruction(actual, reconstructed, feature_idx=0, feature_name="Temperature", save_path=None):
    plt.figure(figsize=(10, 4))
    plt.plot(actual[:, feature_idx], label="Actual")
    plt.plot(reconstructed[:, feature_idx], label="Reconstructed")
    plt.title(f"Actual vs Reconstructed - {feature_name}")
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()


def plot_anomaly_scores(errors, threshold, save_path=None):
    plt.figure(figsize=(10, 4))
    plt.plot(errors, label="Reconstruction Error")
    plt.axhline(y=threshold, color="r", linestyle="--", label="Anomaly Threshold")
    plt.title("Anomaly Scores Over Time")
    plt.xlabel("Window Index")
    plt.ylabel("Reconstruction Error (MSE)")
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()
