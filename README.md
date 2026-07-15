# Smart Weather Anomaly Detector

LSTM Encoder-Decoder (Autoencoder) based system for detecting sudden weather
anomalies (flash droughts, extreme temperature spikes) in time-series climate data.

## How it works
- **Encoder**: reads a 14-day window of temperature/humidity/wind-speed data and
  compresses it into a context vector (final hidden state).
- **Decoder**: reconstructs the expected 14-day sequence from that context vector.
- **Anomaly detection**: windows with high reconstruction error (above a chosen
  percentile threshold) are flagged as anomalies.

## Project structure
```
smart-weather-anomaly-detector/
├── data/            # raw / processed / external datasets
├── notebooks/        # EDA, preprocessing, training, evaluation notebooks
├── src/               # core source code (config, data, model, train, evaluate...)
├── models/            # saved model checkpoints + scaler
├── outputs/           # plots and logs
├── app/               # optional Flask/Streamlit demo app
├── tests/             # unit tests
├── main.py            # CLI entry point (train / evaluate)
└── requirements.txt
```

## Setup
```bash
python -m venv venv
source venv/bin/activate    # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Download Kaggle weather data
This project expects a canonical CSV at `data/raw/weather.csv`. After installing the
`kaggle` package, make sure your Kaggle API credentials are available at
`%USERPROFILE%\.kaggle\kaggle.json` or through the `KAGGLE_USERNAME` and `KAGGLE_KEY`
environment variables.

Download and normalize a Kaggle weather dataset into the project data folder:
```bash
python -m src.download_kaggle_weather
```

The script downloads a public weather dataset, standardizes it to
`date, temperature, humidity, wind_speed`, and saves the result to
`data/raw/weather.csv` so the EDA notebook can use it directly.

## Run the project
```bash
python main.py --mode download
python main.py --mode eda
python main.py --mode train
python main.py --mode evaluate
```

EDA plots are saved in `outputs/plots/eda/` and evaluation plots are saved in
`outputs/plots/`.

## GUI
Launch the Streamlit app with:
```bash
streamlit run app/streamlit_app.py
```

The GUI uses the saved LSTM autoencoder checkpoint and scaler, and it supports
CSV upload plus an anomaly threshold slider.

## Usage
Place your raw CSV at `data/raw/weather.csv` with columns:
`date, temperature, humidity, wind_speed`

Train:
```bash
python main.py --mode train --data data/raw/weather.csv
```

Evaluate / detect anomalies:
```bash
python main.py --mode evaluate --data data/raw/weather.csv
```

## Notes
- Window size, hidden dims, and other hyperparameters are set in `src/config.py`.
- Scaler is fit only on training data to avoid data leakage, then saved to
  `models/scaler.pkl` for reuse during inference.
- This is an unsupervised anomaly detector, so there is no true classification accuracy; use reconstruction loss and anomaly threshold results instead.
