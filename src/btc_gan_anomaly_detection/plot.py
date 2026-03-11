"""
BTC GAN Anomaly Plotter

Loads a saved autoencoder + discriminator, scores rolling windows of BTC OHLC data,
and highlights the lowest-scoring windows as anomaly “events”.

Use (no retraining):
  python -m btc_gan_anomaly_detection.plot --csv data/raw/BTC-Hourly.csv --model-dir models \\
    --overlay-score --seq-len 48 --calibrate-on all --target-rate 0.01 --event-gap 3
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler

import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import Dense, LeakyReLU, BatchNormalization, LSTM, Reshape, Input
from tensorflow.keras.optimizers import Adam

from matplotlib.lines import Line2D


def set_seeds(seed: int = 42) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def read_btc_csv(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"])
        df = df.sort_values("date")

    needed = ["open", "high", "low", "close"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}. Found: {list(df.columns)}")

    return df.reset_index(drop=True)


def create_sequences(data: np.ndarray, seq_len: int) -> np.ndarray:
    # each sequence is aligned to its *end* timestamp:
    # sequence k ends at time index (seq_len - 1 + k)
    seqs = []
    for end in range(seq_len - 1, len(data)):
        start = end - (seq_len - 1)
        seqs.append(data[start : end + 1])
    return np.asarray(seqs)


def build_autoencoder(input_dim: int, latent_dim: int, width: int) -> tuple[Model, Model]:
    inp = Input(shape=(input_dim,), name="ae_input")
    x = Dense(width, activation="relu", name="enc_dense_1")(inp)
    z = Dense(latent_dim, activation="relu", name="enc_latent")(x)
    x2 = Dense(width, activation="relu", name="dec_dense_1")(z)
    out = Dense(input_dim, activation="linear", name="ae_output")(x2)
    autoencoder = Model(inp, out, name="autoencoder")
    encoder = Model(inp, autoencoder.get_layer("enc_latent").output, name="encoder")
    return autoencoder, encoder


def build_generator(latent_dim: int, seq_len: int, n_features: int) -> Model:
    inp = Input(shape=(latent_dim,), name="g_input")
    x = Dense(seq_len * n_features, name="g_dense")(inp)
    x = LeakyReLU(alpha=0.01, name="g_lrelu")(x)
    x = Reshape((seq_len, n_features), name="g_reshape")(x)
    x = LSTM(128, return_sequences=True, name="g_lstm_1")(x)
    x = BatchNormalization(momentum=0.8, name="g_bn")(x)
    x = LSTM(64, return_sequences=True, name="g_lstm_2")(x)
    out = Dense(n_features, activation="tanh", name="g_out")(x)
    return Model(inp, out, name="generator")


def build_discriminator(seq_len: int, n_features: int) -> Model:
    inp = Input(shape=(seq_len, n_features), name="d_input")
    x = LSTM(128, return_sequences=True, name="d_lstm_1")(inp)
    x = LeakyReLU(alpha=0.01, name="d_lrelu")(x)
    x = LSTM(64, name="d_lstm_2")(x)
    out = Dense(1, activation="sigmoid", name="d_out")(x)
    return Model(inp, out, name="discriminator")


def build_gan(generator: Model, discriminator: Model, latent_dim: int) -> Model:
    discriminator.trainable = False
    z = Input(shape=(latent_dim,), name="gan_input")
    fake_seq = generator(z)
    valid = discriminator(fake_seq)
    return Model(z, valid, name="gan")


def quantile_threshold(scores: np.ndarray, target_rate: float) -> float:
    target_rate = float(np.clip(target_rate, 1e-6, 0.5))
    return float(np.quantile(scores, target_rate))


def cluster_events(score_indices: np.ndarray, scores_all: np.ndarray, gap_steps: int) -> np.ndarray:
    """
    Turn lots of flagged windows into a smaller set of “events”.

    Group windows that occur close together (within gap_steps), then keep the single
    most extreme window in each group (the one with the lowest score).
    """
    if len(score_indices) == 0:
        return score_indices

    idx = np.sort(np.asarray(score_indices, dtype=int))
    events = []
    group = [idx[0]]

    for i in idx[1:]:
        if i - group[-1] <= gap_steps:
            group.append(i)
        else:
            g = np.asarray(group, dtype=int)
            best = g[np.argmin(scores_all[g])]
            events.append(best)
            group = [i]

    g = np.asarray(group, dtype=int)
    best = g[np.argmin(scores_all[g])]
    events.append(best)
    return np.asarray(events, dtype=int)


def glow_line(
    ax,
    x,
    y,
    color: str,
    label: str,
    lw=2.0,
    glow_widths=(12, 8, 5),
    glow_alphas=(0.05, 0.09, 0.14),
):
    for gw, ga in zip(glow_widths, glow_alphas):
        ax.plot(x, y, color=color, linewidth=gw, alpha=ga, solid_capstyle="round", zorder=2)

    line = ax.plot(
        x,
        y,
        color=color,
        linewidth=lw,
        alpha=0.97,
        solid_capstyle="round",
        zorder=3,
        label=label,
    )[0]
    return line


def glow_scatter(ax, x, y, color="#FF2EEA", edge="#00E5FF", s=70, marker="X", z=10):
    ax.scatter(x, y, s=s * 2.8, c=color, alpha=0.10, marker=marker, linewidths=0, zorder=z - 2)
    ax.scatter(x, y, s=s * 1.8, c=color, alpha=0.18, marker=marker, linewidths=0, zorder=z - 1)
    ax.scatter(
        x,
        y,
        s=s,
        c=color,
        edgecolors=edge,
        linewidths=0.9,
        alpha=0.98,
        marker=marker,
        zorder=z,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="data/raw/BTC-Hourly.csv")
    p.add_argument("--out", default="reports/figures/btc_gan_anomalies.png")
    p.add_argument("--model-dir", default="models")
    p.add_argument("--retrain", action="store_true", help="Only if you explicitly want to retrain.")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--seq-len", type=int, default=48)
    p.add_argument("--use-volume", action="store_true")
    p.add_argument("--latent-features", type=int, default=3)
    p.add_argument("--ae-width", type=int, default=12)

    p.add_argument("--ae-epochs", type=int, default=80)
    p.add_argument("--gan-epochs", type=int, default=80)
    p.add_argument("--batch-ae", type=int, default=256)
    p.add_argument("--batch-gan", type=int, default=32)

    p.add_argument("--gan-lr", type=float, default=2e-4)
    p.add_argument("--gan-beta1", type=float, default=0.5)
    p.add_argument("--latent-dim", type=int, default=96)

    p.add_argument("--calib-split", type=float, default=0.70)
    p.add_argument("--calibrate-on", choices=["all", "train"], default="all")
    p.add_argument("--target-rate", type=float, default=0.005)
    p.add_argument("--event-gap", type=int, default=6)
    p.add_argument("--max-labels", type=int, default=10)

    p.add_argument("--overlay-score", action="store_true")
    p.add_argument("--dpi", type=int, default=180)
    p.add_argument("--report", default="", help="Optional JSON report filename.")
    args = p.parse_args()

    set_seeds(args.seed)
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    tf.get_logger().setLevel("ERROR")

    df = read_btc_csv(args.csv)
    x = pd.to_datetime(df["date"]).values if "date" in df.columns else np.arange(len(df))
    close = df["close"].astype(float).values

    cols = ["open", "high", "low", "close"]
    if args.use_volume and "volume" in df.columns:
        cols.append("volume")
    feats = df[cols].astype(float).values

    n = len(df)
    seq_len = args.seq_len
    if n <= seq_len + 10:
        raise ValueError(f"Not enough rows ({n}) for --seq-len {seq_len}.")

    split = int(max(seq_len + 10, n * args.calib_split))
    split = min(split, n - 1)

    # fit scaling on the early segment, then apply it to the full series
    scaler = MinMaxScaler()
    feats_train_scaled = scaler.fit_transform(feats[:split])
    feats_all_scaled = scaler.transform(feats)
    input_dim = feats_all_scaled.shape[1]

    os.makedirs(args.model_dir, exist_ok=True)
    ae_path = os.path.join(args.model_dir, "autoencoder.keras")
    d_path = os.path.join(args.model_dir, "discriminator.keras")

    if (not args.retrain) and os.path.exists(ae_path):
        autoencoder = tf.keras.models.load_model(ae_path)
        encoder = Model(autoencoder.input, autoencoder.get_layer("enc_latent").output)
    else:
        autoencoder, encoder = build_autoencoder(
            input_dim=input_dim,
            latent_dim=args.latent_features,
            width=max(args.ae_width, args.latent_features * 4),
        )
        autoencoder.compile(optimizer=Adam(learning_rate=1e-3), loss="mse")
        autoencoder.fit(
            feats_train_scaled,
            feats_train_scaled,
            epochs=args.ae_epochs,
            batch_size=args.batch_ae,
            shuffle=True,
            validation_split=0.2,
            verbose=1,
        )
        autoencoder.save(ae_path)

    latent_all = encoder.predict(feats_all_scaled, verbose=0)
    latent_train = latent_all[:split]

    seqs_all = create_sequences(latent_all, seq_len)
    seqs_train = create_sequences(latent_train, seq_len)

    # sequence k ends at df index (seq_len - 1 + k)
    end_times = np.arange(seq_len - 1, n)

    if (not args.retrain) and os.path.exists(d_path):
        discriminator = tf.keras.models.load_model(d_path)
    else:
        discriminator = build_discriminator(seq_len, args.latent_features)
        discriminator.compile(
            loss="binary_crossentropy",
            optimizer=Adam(args.gan_lr, args.gan_beta1),
            metrics=["accuracy"],
        )
        generator = build_generator(args.latent_dim, seq_len, args.latent_features)
        gan = build_gan(generator, discriminator, args.latent_dim)
        gan.compile(loss="binary_crossentropy", optimizer=Adam(args.gan_lr, args.gan_beta1))

        epochs = args.gan_epochs
        batch_size = max(8, args.batch_gan)
        half = batch_size // 2

        for epoch in range(epochs):
            ridx = np.random.randint(0, len(seqs_train), half)
            real = seqs_train[ridx]
            noise = np.random.normal(0, 1, (half, args.latent_dim))
            fake = generator.predict(noise, verbose=0)

            discriminator.train_on_batch(real, np.ones((half, 1)))
            discriminator.train_on_batch(fake, np.zeros((half, 1)))

            noise = np.random.normal(0, 1, (batch_size, args.latent_dim))
            gan.train_on_batch(noise, np.ones((batch_size, 1)))

            if epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1:
                print(f"[GAN] epoch {epoch+1:>4}/{epochs}")

        discriminator.save(d_path)

    scores_all = discriminator.predict(seqs_all, verbose=0).reshape(-1)

    train_mask = end_times < split
    scores_train = scores_all[train_mask]

    thr_base = scores_all if args.calibrate_on == "all" else scores_train
    thr = quantile_threshold(thr_base, args.target_rate)
    anomalies = scores_all <= thr

    anomaly_time_idx = end_times[anomalies]
    anomaly_score_idx = anomaly_time_idx - (seq_len - 1)

    events_score_idx = cluster_events(anomaly_score_idx, scores_all, gap_steps=max(1, args.event_gap))
    events_time_idx = events_score_idx + (seq_len - 1)

    if args.report:
        q_report = {q: float(np.quantile(scores_all, q)) for q in [0.001, 0.005, 0.01, 0.05, 0.5, 0.95]}
        rep = {
            "csv": args.csv,
            "n_rows": int(n),
            "seq_len": int(seq_len),
            "split_index": int(split),
            "calibrate_on": args.calibrate_on,
            "target_rate": float(args.target_rate),
            "threshold": float(thr),
            "score_quantiles": q_report,
            "windows_total": int(len(scores_all)),
            "windows_flagged": int(anomalies.sum()),
            "events": int(len(events_time_idx)),
            "event_gap": int(args.event_gap),
        }
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)

    PRICE_COLOR = "#00E5FF"  # cyan
    SCORE_COLOR = "#7CFF6B"  # green

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(16, 8), dpi=args.dpi)
    ax = fig.add_subplot(111)

    ax.grid(True, which="major", alpha=0.12, linewidth=0.8)
    ax.grid(True, which="minor", alpha=0.05, linewidth=0.6)
    ax.minorticks_on()

    price_line = glow_line(ax, x, close, color=PRICE_COLOR, label="Close price (USD)", lw=2.0)

    # lightly mark the early segment used for fitting the scaler
    ax.axvspan(x[0], x[split - 1], alpha=0.06, zorder=1)

    if len(anomaly_time_idx) > 0:
        cap = 2500
        if len(anomaly_time_idx) > cap:
            keep = np.argsort(scores_all[anomaly_score_idx])[:cap]
            anomaly_time_idx_vis = anomaly_time_idx[keep]
        else:
            anomaly_time_idx_vis = anomaly_time_idx

        ax.scatter(
            x[anomaly_time_idx_vis],
            close[anomaly_time_idx_vis],
            s=10,
            alpha=0.20,
            marker="o",
            linewidths=0,
            zorder=5,
        )

    if len(events_time_idx) > 0:
        s = 95 if len(events_time_idx) < 400 else 55
        glow_scatter(ax, x[events_time_idx], close[events_time_idx], s=s, marker="X", z=12)

        ev_scores = scores_all[events_score_idx]
        label_order = np.argsort(ev_scores)[: max(0, args.max_labels)]
        for rank, j in enumerate(label_order, start=1):
            ti = int(events_time_idx[j])
            ax.annotate(
                f"E{rank}",
                (x[ti], close[ti]),
                textcoords="offset points",
                xytext=(8, 10),
                fontsize=10,
                alpha=0.92,
                fontweight="bold",
                zorder=13,
            )

    title = "BTC/USD — GAN-Scored Anomaly Events (Hourly)"
    subtitle = (
        f"Window={seq_len}h | calibrate_on={args.calibrate_on} | "
        f"target_rate={args.target_rate*100:.2f}% | events={len(events_time_idx)} | thr={thr:.4f}"
    )
    ax.set_title(title, fontsize=18, pad=12, fontweight="bold")
    ax.text(0.01, 0.98, subtitle, transform=ax.transAxes, va="top", ha="left", alpha=0.85, fontsize=11)

    ax.set_xlabel("Time")
    ax.set_ylabel("Close Price (USD)")

    score_line = None
    if args.overlay_score:
        ax2 = ax.twinx()
        score_line = ax2.plot(
            x[end_times],
            scores_all,
            linewidth=1.2,
            alpha=0.28,
            color=SCORE_COLOR,
            label="Discriminator score",
        )[0]
        ax2.axhline(thr, linewidth=1.8, alpha=0.25, color="white")
        ax2.set_ylabel("Discriminator score")
        for spine in ax2.spines.values():
            spine.set_alpha(0.20)

    anomaly_handle = Line2D(
        [0],
        [0],
        marker="X",
        linestyle="None",
        markerfacecolor="#FF2EEA",
        markeredgecolor="#00E5FF",
        markersize=10,
        label="Anomaly event",
        alpha=0.95,
    )

    handles = [price_line, anomaly_handle]
    if score_line is not None:
        handles.insert(1, score_line)

    leg = ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=len(handles),
        fontsize=10,
        frameon=True,
        framealpha=0.22,
        borderpad=0.6,
        handlelength=2.2,
    )
    leg.get_frame().set_edgecolor((1, 1, 1, 0.25))

    for spine in ax.spines.values():
        spine.set_alpha(0.35)

    fig.tight_layout(rect=[0, 0.06, 1, 1])

    fig.savefig(args.out, bbox_inches="tight")
    print(f"Saved: {args.out}")
    plt.show()


if __name__ == "__main__":
    main()
