import argparse
import re
import subprocess
import tempfile
import sys
from pathlib import Path

import pandas as pd

from src import config, utils


DEFAULT_KAGGLE_DATASET = "maharshipandya/weather-dataset-rattle-package"
DEFAULT_OUTPUT_FILE = "weather.csv"
DEFAULT_CITY = "Vancouver"


def _normalize_column_name(column_name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", column_name.lower().strip())


def _find_column(dataframe: pd.DataFrame, candidates: list[str]) -> str:
    normalized_lookup = {
        _normalize_column_name(column_name): column_name for column_name in dataframe.columns
    }
    for candidate in candidates:
        normalized_candidate = _normalize_column_name(candidate)
        if normalized_candidate in normalized_lookup:
            return normalized_lookup[normalized_candidate]
    raise ValueError(f"Could not find any of these columns: {', '.join(candidates)}")


def standardize_weather_frame(dataframe: pd.DataFrame) -> pd.DataFrame:
    date_column = _find_column(
        dataframe,
        ["date", "formatted date", "datetime", "timestamp", "time"],
    )
    temperature_column = _find_column(
        dataframe,
        ["temperature", "temp", "temperature c", "temperature(c)", "temp c", "temp(c)"],
    )
    humidity_column = _find_column(dataframe, ["humidity", "humidity percent", "humid"])
    wind_speed_column = _find_column(
        dataframe,
        ["wind_speed", "wind speed", "wind speed km/h", "windspeed", "windspeed(km/h)"]
    )

    standardized = pd.DataFrame()
    standardized["date"] = pd.to_datetime(dataframe[date_column], errors="coerce")
    standardized["temperature"] = pd.to_numeric(dataframe[temperature_column], errors="coerce")
    standardized["humidity"] = pd.to_numeric(dataframe[humidity_column], errors="coerce")
    standardized["wind_speed"] = pd.to_numeric(dataframe[wind_speed_column], errors="coerce")

    standardized = standardized.dropna(subset=["date"])
    standardized = standardized.sort_values("date").reset_index(drop=True)
    standardized = standardized[["date", "temperature", "humidity", "wind_speed"]]
    return standardized


def _load_split_weather_csv(raw_dir: Path, filename: str) -> pd.DataFrame:
    file_path = raw_dir / filename
    if not file_path.exists():
        raise FileNotFoundError(f"Missing split dataset file: {file_path}")
    return pd.read_csv(file_path)


def merge_local_split_weather_files(
    raw_dir: str | Path = config.RAW_DATA_DIR,
    city: str = DEFAULT_CITY,
    output_path: str | Path | None = None,
) -> Path:
    raw_dir = Path(raw_dir)
    if output_path is None:
        output_path = raw_dir / DEFAULT_OUTPUT_FILE
    output_path = Path(output_path)

    temperature_df = _load_split_weather_csv(raw_dir, "temperature.csv")
    humidity_df = _load_split_weather_csv(raw_dir, "humidity.csv")
    wind_speed_df = _load_split_weather_csv(raw_dir, "wind_speed.csv")

    required_frames = {
        "temperature": temperature_df,
        "humidity": humidity_df,
        "wind_speed": wind_speed_df,
    }
    for feature_name, dataframe in required_frames.items():
        if city not in dataframe.columns:
            raise KeyError(f"City '{city}' not found in {feature_name}.csv")

    merged = pd.DataFrame({
        "date": pd.to_datetime(temperature_df["datetime"], errors="coerce"),
        "temperature": pd.to_numeric(temperature_df[city], errors="coerce"),
        "humidity": pd.to_numeric(humidity_df[city], errors="coerce"),
        "wind_speed": pd.to_numeric(wind_speed_df[city], errors="coerce"),
    })
    merged = merged.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    merged = merged.drop_duplicates(subset=["date"], keep="first")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_path, index=False)
    return output_path


def download_kaggle_dataset(dataset_slug: str, destination_dir: Path) -> Path:
    destination_dir.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "kaggle", "datasets", "download", "-d", dataset_slug, "-p", str(destination_dir), "--unzip"]
    subprocess.run(command, check=True)
    return destination_dir


def find_source_csv(extracted_dir: Path, explicit_path: str | None = None) -> Path:
    if explicit_path:
        candidate = extracted_dir / explicit_path
        if candidate.exists():
            return candidate
        raise FileNotFoundError(f"Could not find CSV at {candidate}")

    csv_files = sorted(extracted_dir.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {extracted_dir}")
    return csv_files[0]


def download_and_prepare_weather_dataset(
    dataset_slug: str = DEFAULT_KAGGLE_DATASET,
    source_csv: str | None = None,
    output_path: str | Path | None = None,
    city: str = DEFAULT_CITY,
) -> Path:
    utils.ensure_dirs(config.RAW_DATA_DIR)
    if output_path is None:
        output_path = Path(config.RAW_DATA_DIR) / DEFAULT_OUTPUT_FILE
    output_path = Path(output_path)

    local_split_files = [
        Path(config.RAW_DATA_DIR) / "temperature.csv",
        Path(config.RAW_DATA_DIR) / "humidity.csv",
        Path(config.RAW_DATA_DIR) / "wind_speed.csv",
    ]
    if source_csv is None and all(path.exists() for path in local_split_files):
        return merge_local_split_weather_files(config.RAW_DATA_DIR, city=city, output_path=output_path)

    with tempfile.TemporaryDirectory(prefix="kaggle_weather_") as temp_dir:
        download_root = download_kaggle_dataset(dataset_slug, Path(temp_dir))
        source_csv_path = find_source_csv(download_root, source_csv)
        dataframe = pd.read_csv(source_csv_path)
        standardized = standardize_weather_frame(dataframe)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        standardized.to_csv(output_path, index=False)

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and standardize a Kaggle weather dataset")
    parser.add_argument("--dataset", default=DEFAULT_KAGGLE_DATASET, help="Kaggle dataset slug")
    parser.add_argument("--city", default=DEFAULT_CITY, help="City column to use from the split Kaggle files")
    parser.add_argument(
        "--source-csv",
        default=None,
        help="Optional path to the CSV inside the extracted Kaggle download",
    )
    parser.add_argument(
        "--output",
        default=str(Path(config.RAW_DATA_DIR) / DEFAULT_OUTPUT_FILE),
        help="Canonical CSV path to write for the project",
    )
    args = parser.parse_args()

    output_path = download_and_prepare_weather_dataset(args.dataset, args.source_csv, args.output, args.city)
    print(f"Saved standardized weather data to {output_path}")


if __name__ == "__main__":
    main()