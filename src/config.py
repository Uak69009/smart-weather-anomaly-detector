import os
import torch

# ===== Paths =====
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models", "checkpoints")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")
PLOTS_DIR = os.path.join(BASE_DIR, "outputs", "plots")
EDA_PLOTS_DIR = os.path.join(PLOTS_DIR, "eda")
LOGS_DIR = os.path.join(BASE_DIR, "outputs", "logs")

# ===== Data =====
FEATURES = ["temperature", "humidity", "wind_speed"]
WINDOW_SIZE = 14          # 14-day window (as per project blueprint)
TRAIN_SPLIT = 0.8

# ===== Model =====
INPUT_DIM = len(FEATURES)
HIDDEN_DIM = 64
NUM_LAYERS = 2
DROPOUT = 0.2

# ===== Training =====
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
EPOCHS = 100
EARLY_STOPPING_PATIENCE = 10
EARLY_STOPPING_MIN_DELTA = 1e-5
GRAD_CLIP_NORM = 1.0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ===== Anomaly Detection =====
THRESHOLD_PERCENTILE = 95   # top 5% reconstruction error = anomaly

TRAIN_HISTORY_PATH = os.path.join(BASE_DIR, "outputs", "logs", "training_history.json")
TRAIN_HISTORY_CSV = os.path.join(BASE_DIR, "outputs", "logs", "training_history.csv")
EVALUATION_METRICS_PATH = os.path.join(BASE_DIR, "outputs", "logs", "evaluation_metrics.json")
EVALUATION_ERRORS_PATH = os.path.join(BASE_DIR, "outputs", "logs", "evaluation_errors.csv")

SEED = 42
