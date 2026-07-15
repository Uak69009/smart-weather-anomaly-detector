from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.data_loader import load_raw_data, handle_missing_values, create_sliding_windows
from src.inference import load_trained_model
from src.preprocessing import load_scaler, transform_windows
from src.dataset import get_dataloader


st.set_page_config(
    page_title="Smart Weather Anomaly Detector",
    layout="wide",
    page_icon="🌦️",
)


@st.cache_resource
def load_assets():
    model = load_trained_model()
    scaler = load_scaler()
    return model, scaler


@st.cache_data
def load_artifact_tables():
    training_history = load_csv_if_exists(Path(config.TRAIN_HISTORY_CSV))
    evaluation_metrics = load_json_if_exists(Path(config.EVALUATION_METRICS_PATH))
    evaluation_errors = load_csv_if_exists(Path(config.EVALUATION_ERRORS_PATH))
    return training_history, evaluation_metrics, evaluation_errors


@st.cache_data
def load_frame(path_value: str) -> pd.DataFrame:
    return load_raw_data(path_value)


def load_json_if_exists(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as file_handle:
        return json.load(file_handle)


def load_csv_if_exists(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_data(uploaded_file: object | None, default_path: Path) -> pd.DataFrame:
    if uploaded_file is not None:
        temp_path = Path(config.RAW_DATA_DIR) / "uploaded_weather.csv"
        temp_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path.write_bytes(uploaded_file.getbuffer())
        return load_raw_data(str(temp_path))
    return load_raw_data(str(default_path))


def build_windows(frame: pd.DataFrame) -> pd.DataFrame:
    cleaned = handle_missing_values(frame.copy())
    values = cleaned[config.FEATURES].values
    windows = create_sliding_windows(values, config.WINDOW_SIZE)
    return cleaned, windows


def plot_window_comparison(actual: pd.DataFrame, reconstructed: pd.DataFrame, index: int):
    fig, axes = plt.subplots(len(config.FEATURES), 1, figsize=(12, 8), sharex=True)
    if len(config.FEATURES) == 1:
        axes = [axes]

    for axis, feature_name in zip(axes, config.FEATURES):
        axis.plot(actual["date"], actual[feature_name], label="Actual", color="#1f77b4")
        axis.plot(reconstructed["date"], reconstructed[feature_name], label="Reconstructed", color="#ff7f0e")
        axis.set_title(f"Window {index} - {feature_name}")
        axis.legend(loc="best")

    plt.tight_layout()
    return fig


def display_artifact_image(image_path: Path, title: str):
    if image_path.exists():
        st.subheader(title)
        st.image(str(image_path), width="stretch")
    else:
        st.info(f"{title} is not available yet. Run training/evaluation first.")


def display_download_button(path: Path, label: str, mime: str):
    if path.exists():
        st.download_button(label, data=path.read_bytes(), file_name=path.name, mime=mime)


def render_metrics_cards(training_history: pd.DataFrame, evaluation_metrics: dict):
    best_val_loss = float(training_history["val_loss"].min()) if not training_history.empty else None
    threshold = evaluation_metrics.get("threshold")
    anomaly_rate = evaluation_metrics.get("anomaly_rate")
    window_count = evaluation_metrics.get("window_count")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Best Val Loss", f"{best_val_loss:.6f}" if best_val_loss is not None else "n/a")
    col2.metric("Threshold", f"{threshold:.6f}" if threshold is not None else "n/a")
    col3.metric("Anomaly Rate", f"{anomaly_rate * 100:.2f}%" if anomaly_rate is not None else "n/a")
    col4.metric("Windows", f"{window_count:,}" if window_count is not None else "n/a")


st.title("Smart Weather Anomaly Detector")
st.write("Upload a weather CSV or use the prepared dataset to detect anomalies with the trained LSTM autoencoder.")

model, scaler = load_assets()
training_history, evaluation_metrics, evaluation_errors = load_artifact_tables()

uploaded_file = st.file_uploader("Upload a CSV", type=["csv"])
default_data_path = Path(config.RAW_DATA_DIR) / "weather.csv"
data_frame = load_data(uploaded_file, default_data_path)
cleaned_frame, windows = build_windows(data_frame)

if len(windows) == 0:
    st.error("Not enough rows to create sliding windows.")
    st.stop()

selected_window = st.sidebar.slider("Preview window", 0, len(windows) - 1, 0)
threshold = evaluation_metrics.get("threshold", 0.0) if evaluation_metrics else 0.0

render_metrics_cards(training_history, evaluation_metrics)

tab_overview, tab_history, tab_errors, tab_preview = st.tabs([
    "Overview",
    "Training History",
    "Evaluation",
    "Preview",
])

with tab_overview:
    st.subheader("Fresh Run Summary")
    if evaluation_metrics:
        st.json(evaluation_metrics)

    st.subheader("Saved Artifacts")
    display_download_button(Path(config.TRAIN_HISTORY_CSV), "Download training history CSV", "text/csv")
    display_download_button(Path(config.EVALUATION_ERRORS_PATH), "Download evaluation errors CSV", "text/csv")
    display_download_button(Path(config.EVALUATION_METRICS_PATH), "Download evaluation metrics JSON", "application/json")

    st.markdown("### Latest Curves")
    if not training_history.empty:
        st.line_chart(training_history.set_index("epoch")[["train_loss", "val_loss"]], width="stretch")
    else:
        st.info("Training history not found yet. Run training first.")

    if not evaluation_errors.empty:
        evaluation_chart = evaluation_errors.set_index("window_index")[["reconstruction_error"]]
        st.line_chart(evaluation_chart, width="stretch")
        st.scatter_chart(
            evaluation_errors.assign(anomaly_label=evaluation_errors["anomaly"].map({True: 1, False: 0})).set_index("window_index")[["anomaly_label"]],
            width="stretch",
        )
    else:
        st.info("Evaluation errors not found yet. Run evaluation first.")

with tab_history:
    st.subheader("Training History")
    if training_history.empty:
        st.info("Training history not found yet. Run training first.")
    else:
        st.dataframe(training_history, width="stretch")
        history_fig, history_axis = plt.subplots(figsize=(12, 4))
        history_axis.plot(training_history["epoch"], training_history["train_loss"], label="Train Loss", color="#1f77b4")
        history_axis.plot(training_history["epoch"], training_history["val_loss"], label="Validation Loss", color="#ff7f0e")
        history_axis.set_xlabel("Epoch")
        history_axis.set_ylabel("Loss")
        history_axis.legend(loc="best")
        st.pyplot(history_fig, clear_figure=True)
        display_artifact_image(Path(config.PLOTS_DIR) / "loss_curve.png", "Saved Loss Curve")

with tab_errors:
    st.subheader("Evaluation Summary")
    if evaluation_errors.empty:
        st.info("Evaluation errors not found yet. Run evaluation first.")
    else:
        st.dataframe(evaluation_errors.head(50), width="stretch")
    st.caption("The files backing this view are stored in outputs/logs for reproducible evaluation.")
    error_fig, error_axis = plt.subplots(figsize=(12, 4))
    if not evaluation_errors.empty:
        error_axis.plot(evaluation_errors["window_index"], evaluation_errors["reconstruction_error"], label="Reconstruction Error", color="#2c7fb8")
        error_axis.axhline(threshold, color="crimson", linestyle="--", label="Threshold")
        error_axis.set_xlabel("Window Index")
        error_axis.set_ylabel("MSE")
        error_axis.legend(loc="best")
        st.pyplot(error_fig, clear_figure=True)
        display_artifact_image(Path(config.PLOTS_DIR) / "anomaly_scores.png", "Saved Anomaly Scores")
        display_artifact_image(Path(config.PLOTS_DIR) / "error_distribution.png", "Saved Error Distribution")

with tab_preview:
    st.subheader("Window Preview")
    with st.expander("Run live preview reconstruction", expanded=False):
        st.caption("This reconstructs only the selected window and avoids a full-dataset rerun.")
    window_start = selected_window
    window_end = selected_window + config.WINDOW_SIZE
    actual_window = cleaned_frame.iloc[window_start:window_end].reset_index(drop=True)
    window_scaled = scaled_windows[selected_window:selected_window + 1]
    window_tensor = torch.tensor(window_scaled, dtype=torch.float32).to(config.DEVICE)
    reconstructed_scaled = model(window_tensor)
    reconstructed_window = scaler.inverse_transform(reconstructed_scaled.detach().cpu().numpy().reshape(-1, len(config.FEATURES)))
    reconstructed_frame = actual_window.copy()
    reconstructed_frame[config.FEATURES] = reconstructed_window.reshape(config.WINDOW_SIZE, len(config.FEATURES))

    fig = plot_window_comparison(actual_window, reconstructed_frame, selected_window)
    st.pyplot(fig, clear_figure=True)

st.caption("This app uses the trained LSTM autoencoder checkpoint and scaler saved in the project models folder.")