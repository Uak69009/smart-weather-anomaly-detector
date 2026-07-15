import argparse
from src import config, utils
from src.download_kaggle_weather import download_and_prepare_weather_dataset
from src.eda import run_eda
from src.data_loader import load_and_window
from src.preprocessing import (
    fit_scaler, transform_windows, save_scaler,
    train_test_split_windows
)
from src.dataset import get_dataloader
from src.train import train_model
from src.evaluate import compute_reconstruction_errors, compute_threshold, flag_anomalies, save_error_plots, save_evaluation_artifacts


def main():
    parser = argparse.ArgumentParser(description="Smart Weather Anomaly Detector")
    parser.add_argument("--mode", choices=["download", "eda", "train", "evaluate"], required=True)
    parser.add_argument("--data", type=str, default=f"{config.RAW_DATA_DIR}/weather.csv")
    parser.add_argument("--dataset", type=str, default="maharshipandya/weather-dataset-rattle-package")
    parser.add_argument("--city", type=str, default="Vancouver")
    parser.add_argument("--source-csv", type=str, default=None)
    parser.add_argument("--output", type=str, default=f"{config.RAW_DATA_DIR}/weather.csv")
    args = parser.parse_args()

    utils.set_seed(config.SEED)
    utils.ensure_dirs(config.MODEL_DIR, config.PLOTS_DIR, config.LOGS_DIR, config.EDA_PLOTS_DIR)

    if args.mode == "download":
        output_path = download_and_prepare_weather_dataset(args.dataset, args.source_csv, args.output, args.city)
        print(f"Downloaded and prepared dataset at: {output_path}")
        return

    if args.mode == "eda":
        cleaned_df = run_eda(args.data)
        print(f"EDA completed on {len(cleaned_df)} rows. Plots saved to {config.EDA_PLOTS_DIR}")
        return

    windows, df = load_and_window(args.data)
    train_windows, test_windows = train_test_split_windows(windows)

    if len(train_windows) == 0 or len(test_windows) == 0:
        raise ValueError("Not enough data to create train/test windows. Add more rows to the dataset.")

    scaler = fit_scaler(train_windows)
    save_scaler(scaler)

    train_scaled = transform_windows(train_windows, scaler)
    test_scaled = transform_windows(test_windows, scaler)

    train_loader = get_dataloader(train_scaled, config.BATCH_SIZE, shuffle=True)
    test_loader = get_dataloader(test_scaled, config.BATCH_SIZE, shuffle=False)

    if args.mode == "train":
        model, train_losses, val_losses = train_model(train_loader, test_loader)
        utils.plot_loss_curve(train_losses, val_losses, save_path=f"{config.PLOTS_DIR}/loss_curve.png")

    elif args.mode == "evaluate":
        from src.inference import load_trained_model
        model = load_trained_model()
        errors = compute_reconstruction_errors(model, test_loader)
        threshold = compute_threshold(errors)
        anomalies = flag_anomalies(errors, threshold)
        save_error_plots(errors, threshold, save_dir=config.PLOTS_DIR)
        save_evaluation_artifacts(errors, threshold, anomalies, save_dir=config.LOGS_DIR)
        print(f"Threshold: {threshold:.6f} | Anomalies found: {anomalies.sum()} / {len(anomalies)}")


if __name__ == "__main__":
    main()
