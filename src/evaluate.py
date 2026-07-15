import torch
import numpy as np
import json
from src import config
from pathlib import Path
from src import utils


def compute_reconstruction_errors(model, dataloader):
    """Har window ka mean squared error return karta hai."""
    model.eval()
    errors = []

    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(config.DEVICE)
            output = model(x)
            # per-sample MSE (batch, seq_len, features) -> (batch,)
            batch_errors = torch.mean((output - x) ** 2, dim=(1, 2))
            errors.extend(batch_errors.cpu().numpy())

    return np.array(errors)


def compute_threshold(errors: np.ndarray, percentile: int = None) -> float:
    if percentile is None:
        percentile = config.THRESHOLD_PERCENTILE
    return np.percentile(errors, percentile)


def flag_anomalies(errors: np.ndarray, threshold: float) -> np.ndarray:
    """True/False array jahan True = anomaly."""
    return errors > threshold

def save_error_plots(errors: np.ndarray, threshold: float, save_dir: str | Path = None) -> None:
    if save_dir is None:
        save_dir = config.PLOTS_DIR
    save_dir = Path(save_dir)
    utils.ensure_dirs(save_dir)

    utils.plot_anomaly_scores(errors, threshold, save_path=str(save_dir / "anomaly_scores.png"))

    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 4))
    plt.hist(errors, bins=30, color="#4c78a8", alpha=0.85)
    plt.axvline(threshold, color="crimson", linestyle="--", label=f"Threshold {threshold:.6f}")
    plt.title("Reconstruction Error Distribution")
    plt.xlabel("Reconstruction Error")
    plt.ylabel("Count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_dir / "error_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()


def save_evaluation_artifacts(errors: np.ndarray, threshold: float, anomalies: np.ndarray, save_dir: str | Path = None) -> None:
    if save_dir is None:
        save_dir = config.LOGS_DIR
    save_dir = Path(save_dir)
    utils.ensure_dirs(save_dir)

    metrics = {
        "threshold": float(threshold),
        "window_count": int(len(errors)),
        "anomaly_count": int(anomalies.sum()),
        "anomaly_rate": float(anomalies.mean()),
        "error_mean": float(np.mean(errors)),
        "error_std": float(np.std(errors)),
        "error_min": float(np.min(errors)),
        "error_max": float(np.max(errors)),
        "error_p50": float(np.percentile(errors, 50)),
        "error_p95": float(np.percentile(errors, 95)),
        "error_p99": float(np.percentile(errors, 99)),
    }

    with open(config.EVALUATION_METRICS_PATH, "w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)

    import pandas as pd

    evaluation_frame = pd.DataFrame({
        "window_index": list(range(len(errors))),
        "reconstruction_error": errors,
        "anomaly": anomalies,
    })
    evaluation_frame.to_csv(config.EVALUATION_ERRORS_PATH, index=False)
