import argparse
import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, TerminateOnNaN
from tensorflow.keras.layers import Conv1D, Dense, Dropout, Input, LSTM, MaxPooling1D, Bidirectional
from tensorflow.keras.losses import Huber
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

from model_utils import (
    DEFAULT_MAX_ROWS,
    SEQUENCE_FEATURE_COLS,
    TARGET_COL,
    calc_metrics,
    ensure_output_dir,
    load_base_dataframe,
    save_metrics_csv,
    save_prediction_csv,
    save_prediction_plot,
    split_train_test_time_series,
    get_feature_cols,
)

SEED = 42
DEFAULT_WINDOW_SIZE = 60
DEFAULT_EPOCHS = 80
DEFAULT_BATCH_SIZE = 128
MODEL_PREFIX = "01_CNN_LSTM"
MODEL_TITLE = "CNN+LSTM Prediction Results"

def create_sequence_view(values, window_size):
    sample_count = len(values) - window_size
    if sample_count <= 0:
        raise ValueError(f"Not enough rows ({len(values)}) for window_size={window_size}.")
    windows = np.lib.stride_tricks.sliding_window_view(values, window_shape=window_size, axis=0)[:sample_count]
    return np.transpose(windows, (0, 2, 1))

def split_train_validation(X_train, y_train, validation_split):
    val_size = int(len(X_train) * validation_split)
    if val_size <= 0 or val_size >= len(X_train):
        raise ValueError("validation_split results in an empty train or validation split.")
    split_idx = len(X_train) - val_size
    return X_train[:split_idx], X_train[split_idx:], y_train[:split_idx], y_train[split_idx:]

def prepare_dataset(data_path=None, max_rows=DEFAULT_MAX_ROWS, window_size=DEFAULT_WINDOW_SIZE, smooth_window=5):
    df, resolved_path = load_base_dataframe(data_path, max_rows=max_rows)
    
    feature_cols = get_feature_cols(resolved_path)
    
    input_values = df[feature_cols + [TARGET_COL]].to_numpy(dtype=np.float32, copy=True)
    target_values = df[TARGET_COL].to_numpy(dtype=np.float32, copy=True).reshape(-1, 1)

    # 滑动平均平滑：对输入特征做 rolling mean 降噪
    if smooth_window > 1:
        input_df = pd.DataFrame(input_values)
        input_values = input_df.rolling(window=smooth_window, min_periods=1, center=True).mean().to_numpy(dtype=np.float32)

    scaler_X = MinMaxScaler(feature_range=(0, 1))
    input_scaled = scaler_X.fit_transform(input_values).astype(np.float32)
    input_scaled = np.clip(input_scaled, 0.0, 1.0)

    scaler_y = StandardScaler()
    y_scaled = scaler_y.fit_transform(target_values[window_size:]).astype(np.float32)

    X_scaled = create_sequence_view(input_scaled, window_size).astype(np.float32, copy=False)
    return df, resolved_path, X_scaled, y_scaled, scaler_y

def build_model(
    ntimesteps,
    nfeatures,
    conv_filters=64,
    kernel_size=5,
    pool_size=2,
    lstm_units_1=128,
    lstm_units_2=64,
    dropout=0.2,
    learning_rate=5e-4,
    clipnorm=1.0,
):
    model = Sequential([
        Input(shape=(ntimesteps, nfeatures)),
        Conv1D(filters=conv_filters, kernel_size=kernel_size, activation="relu", padding="same"),
        MaxPooling1D(pool_size=pool_size, padding="same"),
        Bidirectional(LSTM(lstm_units_1)),
        Dropout(dropout),
        Dense(1),
    ])
    model.compile(
        optimizer=Adam(learning_rate=learning_rate, clipnorm=clipnorm),
        loss=Huber(),
        metrics=["mae"],
    )
    return model

def inverse_transform_outputs(scaler_y, y_scaled, y_pred_scaled):
    y_pred = scaler_y.inverse_transform(y_pred_scaled)
    y_true = scaler_y.inverse_transform(y_scaled)
    y_pred = np.clip(y_pred, 0.0, None)
    return y_true, y_pred

def train_and_evaluate(
    data_path=None,
    output_dir="output_excel",
    max_rows=DEFAULT_MAX_ROWS,
    window_size=DEFAULT_WINDOW_SIZE,
    batch_size=DEFAULT_BATCH_SIZE,
    epochs=DEFAULT_EPOCHS,
    validation_split=0.1,
    train_ratio=0.8,
    verbose=1,
    save_outputs=True,
    conv_filters=64,
    kernel_size=5,
    pool_size=2,
    lstm_units_1=128,
    lstm_units_2=64,
    dropout=0.2,
    learning_rate=5e-4,
    clipnorm=1.0,
    early_stopping_patience=10,
    lr_patience=5,
    min_lr=1e-5,
):
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    output_dir = ensure_output_dir(output_dir)
    df, resolved_path, X_scaled, y_scaled, scaler_y = prepare_dataset(
        data_path=data_path,
        max_rows=max_rows,
        window_size=window_size,
    )
    nsamples, ntimesteps, nfeatures = X_scaled.shape

    X_train_full, X_test, y_train_full, y_test = split_train_test_time_series(
        X_scaled,
        y_scaled,
        train_ratio=train_ratio,
    )
    X_train, X_val, y_train, y_val = split_train_validation(X_train_full, y_train_full, validation_split)

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=early_stopping_patience, restore_best_weights=True, verbose=verbose),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=lr_patience, min_lr=min_lr, verbose=verbose),
        TerminateOnNaN(),
    ]

    model = build_model(
        ntimesteps=ntimesteps,
        nfeatures=nfeatures,
        conv_filters=conv_filters,
        kernel_size=kernel_size,
        pool_size=pool_size,
        lstm_units_1=lstm_units_1,
        lstm_units_2=lstm_units_2,
        dropout=dropout,
        learning_rate=learning_rate,
        clipnorm=clipnorm,
    )
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        callbacks=callbacks,
        verbose=verbose,
    )

    y_train_true, y_train_pred = inverse_transform_outputs(scaler_y, y_train_full, model.predict(X_train_full, verbose=0))
    y_val_true, y_val_pred = inverse_transform_outputs(scaler_y, y_val, model.predict(X_val, verbose=0))
    y_test_true, y_test_pred = inverse_transform_outputs(scaler_y, y_test, model.predict(X_test, verbose=0))

    if not np.isfinite(y_train_pred).all() or not np.isfinite(y_test_pred).all():
        raise ValueError("Model predictions contain NaN or inf after training.")

    train_metrics = calc_metrics(y_train_true, y_train_pred)
    val_metrics = calc_metrics(y_val_true, y_val_pred)
    test_metrics = calc_metrics(y_test_true, y_test_pred)

    if save_outputs:
        save_prediction_csv(y_test_true, y_test_pred, output_dir, MODEL_PREFIX)
        save_metrics_csv(train_metrics, test_metrics, output_dir, MODEL_PREFIX)
        save_prediction_plot(y_test_true, y_test_pred, output_dir, MODEL_PREFIX, MODEL_TITLE)

    return {
        "model": model,
        "history": history.history,
        "data_path": resolved_path,
        "raw_rows": len(df),
        "sizes": {
            "samples": nsamples,
            "train_full": len(X_train_full),
            "train": len(X_train),
            "val": len(X_val),
            "test": len(X_test),
        },
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }

def build_arg_parser():
    parser = argparse.ArgumentParser(description="Local training for CNN+LSTM model.")
    parser.add_argument("--data", default=None, help="Path to input xlsx file.")
    parser.add_argument("--output_dir", default="output_excel", help="Output directory.")
    parser.add_argument("--max_rows", type=int, default=DEFAULT_MAX_ROWS, help="Maximum number of rows to use. Use -1 for all rows.")
    parser.add_argument("--window_size", type=int, default=DEFAULT_WINDOW_SIZE, help="Window size.")
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size.")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Epochs.")
    parser.add_argument("--learning_rate", type=float, default=5e-4, help="Learning rate.")
    parser.add_argument("--lr_patience", type=int, default=5, help="LR patience.")
    parser.add_argument("--kernel_size", type=int, default=5, help="Kernel size.")
    return parser

def main():
    args = build_arg_parser().parse_args()
    max_rows = None if args.max_rows is not None and args.max_rows <= 0 else args.max_rows
    results = train_and_evaluate(
        data_path=args.data,
        output_dir=args.output_dir,
        max_rows=max_rows,
        window_size=args.window_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        lr_patience=args.lr_patience,
        kernel_size=args.kernel_size,
        save_outputs=True,
        verbose=2,
    )

    print(f"Data file: {results['data_path']}")
    print(f"Raw rows used: {results['raw_rows']}")
    print(
        "Train size: {train_full}, Val size: {val}, Test size: {test}".format(
            **results["sizes"]
        )
    )
    print("Train Metrics:", results["train_metrics"])
    print("Val Metrics  :", results["val_metrics"])
    print("Test Metrics :", results["test_metrics"])
    print(f"Done. Outputs saved to: {args.output_dir}")

if __name__ == "__main__":
    main()
