# BTC GAN Anomaly Detection

Anomaly detection on hourly BTC/USD price data using a GAN with an autoencoder-compressed latent space. A trained LSTM discriminator scores rolling windows of OHLC data, and the lowest-scoring windows are flagged and clustered into discrete anomaly events.

<p align="center">
  <img src="reports/figures/btc_gan_anomalies.png" alt="BTC/USD anomaly events scored by LSTM discriminator" width="100%">
</p>

## Approach

The pipeline has three stages:

1. A small dense autoencoder compresses each OHLC timestep into a low-dimensional latent vector.
2. Latent vectors are stacked into rolling windows (default 48 hours) and fed to an LSTM discriminator trained adversarially against a generator.
3. Windows scoring below a quantile threshold (e.g., bottom 1%) are flagged. Nearby flagged windows are collapsed into single event markers so the output stays readable.

Using a quantile-based threshold instead of a fixed score cutoff keeps the anomaly rate stable across different window sizes and datasets.

## Project layout

```
src/btc_gan_anomaly_detection/
    plot.py         main module: model loading, scoring, plotting
    cli.py          CLI entry point
data/raw/           hourly OHLC data (BTC-Hourly.csv)
models/             saved autoencoder + discriminator weights (.keras)
reports/figures/    generated plots
scripts/            training and evaluation utilities
notebooks/          exploratory analysis
```

## Setup

Tested on Linux with Conda and Python 3.10.

```bash
conda create -n btc-gan-viz python=3.10 -y
conda activate btc-gan-viz

conda install -y -c conda-forge numpy pandas matplotlib scikit-learn
pip install tensorflow
```

## Usage

Generate the anomaly plot using the pretrained models (no retraining required):

```bash
mkdir -p reports/figures

python -m btc_gan_anomaly_detection.plot \
  --csv data/raw/BTC-Hourly.csv \
  --model-dir models \
  --overlay-score \
  --seq-len 48 \
  --calibrate-on all \
  --target-rate 0.01 \
  --event-gap 3 \
  --out reports/figures/btc_gan_anomalies.png
```

To retrain from scratch instead of using the saved weights:

```bash
python -m btc_gan_anomaly_detection.plot \
  --csv data/raw/BTC-Hourly.csv \
  --retrain \
  --overlay-score
```

## Reading the chart

- Cyan line (left axis) -- BTC close price in USD.
- Green line (right axis) -- discriminator score, enabled with `--overlay-score`.
- Magenta X markers -- anomaly events (clustered from individual low-score windows).
- Faint shaded region -- the early segment used to fit the scaler.

## Anomaly selection

1. Compute a discriminator score (sigmoid output) for every rolling window.
2. Set a target anomaly rate `r` (e.g., 0.01).
3. Take the `r`-quantile of the score distribution as the threshold.
4. Flag all windows scoring at or below that threshold.
5. Cluster adjacent flagged windows and keep the single lowest-scoring window per cluster.

This gives a predictable number of anomalies without requiring a hand-picked score cutoff.

## Parameters

- `--seq-len` -- window size in hours (default 48). 48 = 2 days, 72 = 3 days, etc.
- `--target-rate` -- fraction of windows to flag (default 0.005). 0.01 = 1%.
- `--event-gap` -- minimum gap in hours between distinct events (default 6).
- `--calibrate-on` -- which scores to derive the threshold from. `all` uses the full distribution (stable counts); `train` uses only the early period (can drift).
- `--overlay-score` -- render the discriminator score on a secondary axis.
