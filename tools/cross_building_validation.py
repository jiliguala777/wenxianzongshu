"""
Cross-Building Generalization Validation Script

Train on Building 1 data, test on Building 2 data.
Runs all 7 models and outputs metrics + prediction plots for each.
"""
import argparse
import importlib.util
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add models directory to path so model_utils can be imported
REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
if str(MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(MODELS_DIR))

from model_utils import (
    DEFAULT_MAX_ROWS,
    FEATURE_COLS,
    SEQUENCE_FEATURE_COLS,
    TARGET_COL,
    build_lag_feature_dataset,
    calc_metrics,
    ensure_output_dir,
    load_base_dataframe,
    save_metrics_csv,
    save_prediction_csv,
    save_prediction_plot,
)

# ── Default data paths ──────────────────────────────────────────
TRAIN_DATA_DIR = REPO_ROOT / "train_data"
TEST_DATA_DIR = REPO_ROOT / "test_data"

# Mapping: interval -> (train_file, test_file)
INTERVAL_MAP = {
    "1": (
        TRAIN_DATA_DIR / "data_1_with_time_features_normalized.xlsx",
        TEST_DATA_DIR / "data_2.1_with_time_features_normalized.xlsx",
    ),
    "5": (
        TRAIN_DATA_DIR / "data_5_with_time_features_normalized.xlsx",
        TEST_DATA_DIR / "data_2.5_with_time_features_normalized.xlsx",
    ),
    "10": (
        TRAIN_DATA_DIR / "data_10_with_time_features_normalized.xlsx",
        TEST_DATA_DIR / "data_2.10_with_time_features_normalized.xlsx",
    ),
    "30": (
        TRAIN_DATA_DIR / "data_30_with_time_features_normalized.xlsx",
        TEST_DATA_DIR / "data_2.30_with_time_features_normalized.xlsx",
    ),
    "60": (
        TRAIN_DATA_DIR / "data_60_with_time_features_normalized.xlsx",
        TEST_DATA_DIR / "data_2.60_with_time_features_normalized.xlsx",
    ),
}


# ── Sequence model helpers (01-03) ──────────────────────────────
def create_sequence_view(values, window_size):
    from numpy.lib.stride_tricks import sliding_window_view
    sample_count = len(values) - window_size
    if sample_count <= 0:
        raise ValueError(f"Not enough rows ({len(values)}) for window_size={window_size}.")
    windows = sliding_window_view(values, window_shape=window_size, axis=0)[:sample_count]
    return np.transpose(windows, (0, 2, 1))


def prepare_sequence_data(df, feature_cols, target_col, window_size, scaler_X, scaler_y, fit=True):
    """
    Prepare sequence data for models 01-03.
    If fit=True, fit the scalers. If fit=False, only transform (for test data).
    """
    input_values = df[feature_cols + [target_col]].to_numpy(dtype=np.float32, copy=True)
    target_values = df[target_col].to_numpy(dtype=np.float32, copy=True).reshape(-1, 1)

    if fit:
        input_scaled = scaler_X.fit_transform(input_values).astype(np.float32)
    else:
        input_scaled = scaler_X.transform(input_values).astype(np.float32)

    X = create_sequence_view(input_scaled, window_size).astype(np.float32, copy=False)
    y_raw = target_values[window_size:]
    return X, y_raw


def run_sequence_model_cross(
    model_key, train_df, test_df, output_dir,
    window_size=60, batch_size=128, epochs=40, verbose=1,
):
    """Train a sequence model on Building 1, predict on Building 2."""
    import tensorflow as tf
    from sklearn.preprocessing import MinMaxScaler, StandardScaler
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, TerminateOnNaN

    SEED = 42
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    feature_cols = SEQUENCE_FEATURE_COLS

    # Model-specific config
    if model_key == "01":
        prefix = "01_CNN_LSTM"
        title = "CNN+LSTM Cross-Building"
        scaler_X = MinMaxScaler(feature_range=(0, 1))
        scaler_y_type = "log_standard"
    elif model_key == "02":
        prefix = "02_CNN_GRU"
        title = "CNN+GRU Cross-Building"
        scaler_X = StandardScaler()
        scaler_y_type = "minmax"
    elif model_key == "03":
        prefix = "03_LSTM_GRU"
        title = "LSTM+GRU Cross-Building"
        scaler_X = MinMaxScaler(feature_range=(0, 1))
        scaler_y_type = "minmax"
    else:
        raise ValueError(f"Unknown model_key: {model_key}")

    # --- Prepare train data ---
    X_train, y_train_raw = prepare_sequence_data(
        train_df, feature_cols, TARGET_COL, window_size, scaler_X, None, fit=True,
    )

    # Scale y for training
    if scaler_y_type == "log_standard":
        scaler_y = StandardScaler()
        y_train_log = np.log1p(np.maximum(y_train_raw, 0.0))
        y_train_scaled = scaler_y.fit_transform(y_train_log).astype(np.float32)
    else:
        scaler_y = MinMaxScaler(feature_range=(0, 1))
        y_train_scaled = scaler_y.fit_transform(y_train_raw).astype(np.float32)

    # --- Prepare test data (transform only, using TRAIN scalers) ---
    X_test, y_test_raw = prepare_sequence_data(
        test_df, feature_cols, TARGET_COL, window_size, scaler_X, None, fit=False,
    )

    # Validation split from training data
    val_size = int(len(X_train) * 0.1)
    X_tr = X_train[:-val_size]
    X_val = X_train[-val_size:]
    y_tr = y_train_scaled[:-val_size]
    y_val = y_train_scaled[-val_size:]

    nsamples, ntimesteps, nfeatures = X_train.shape

    # Build model
    # Determine correct file name based on prefix
    if model_key == "01":
        file_name = "01_CNN+LSTM.py"
    elif model_key == "02":
        file_name = "02_CNN+GRU.py"
    elif model_key == "03":
        file_name = "03_LSTM+GRU.py"
    
    spec = importlib.util.spec_from_file_location(prefix, MODELS_DIR / file_name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    model = module.build_model(ntimesteps=ntimesteps, nfeatures=nfeatures)

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=verbose),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=verbose),
        TerminateOnNaN(),
    ]

    model.fit(
        X_tr, y_tr,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        callbacks=callbacks,
        verbose=verbose,
    )

    # Predict on test (Building 2)
    y_pred_scaled = model.predict(X_test, verbose=0)

    # Inverse transform
    if scaler_y_type == "log_standard":
        y_pred = np.expm1(scaler_y.inverse_transform(y_pred_scaled))
        y_pred = np.clip(y_pred, 0.0, None)
    else:
        y_pred = scaler_y.inverse_transform(y_pred_scaled)

    y_true = y_test_raw

    # Also predict on train for reference
    y_train_pred_scaled = model.predict(X_train, verbose=0)
    if scaler_y_type == "log_standard":
        y_train_pred = np.expm1(scaler_y.inverse_transform(y_train_pred_scaled))
        y_train_pred = np.clip(y_train_pred, 0.0, None)
    else:
        y_train_pred = scaler_y.inverse_transform(y_train_pred_scaled)

    train_metrics = calc_metrics(y_train_raw, y_train_pred)
    test_metrics = calc_metrics(y_true, y_pred)

    save_prediction_csv(y_true, y_pred, output_dir, prefix)
    save_metrics_csv(train_metrics, test_metrics, output_dir, prefix)
    save_prediction_plot(y_true, y_pred, output_dir, prefix, title)

    return prefix, train_metrics, test_metrics


# ── Ensemble model helpers (04-07) ──────────────────────────────
def run_ensemble_model_cross(
    model_key, train_df, test_df, output_dir, lag_steps=60,
):
    """Train an ensemble model on Building 1, predict on Building 2."""
    SEED = 42
    np.random.seed(SEED)

    feature_cols = FEATURE_COLS

    # Build lag features for BOTH buildings
    X_train, y_train = build_lag_feature_dataset(train_df, feature_cols, TARGET_COL, lag_steps=lag_steps)
    X_test, y_test = build_lag_feature_dataset(test_df, feature_cols, TARGET_COL, lag_steps=lag_steps)

    if model_key == "04":
        from catboost import CatBoostRegressor
        prefix = "04_CatBoost"
        title = "CatBoost Cross-Building"
        model = CatBoostRegressor(
            iterations=700, depth=8, learning_rate=0.03,
            l2_leaf_reg=5.0, loss_function="RMSE",
            random_seed=SEED, verbose=False,
        )
        model.fit(X_train, y_train)
    elif model_key == "05":
        from lightgbm import LGBMRegressor
        prefix = "05_LightGBM"
        title = "LightGBM Cross-Building"
        model = LGBMRegressor(
            random_state=SEED, n_estimators=500,
            learning_rate=0.05, num_leaves=31,
            subsample=0.9, colsample_bytree=0.9,
        )
        model.fit(X_train, y_train)
    elif model_key == "06":
        from sklearn.ensemble import GradientBoostingRegressor
        prefix = "06_GBDT"
        title = "GBDT Cross-Building"
        model = GradientBoostingRegressor(
            random_state=SEED, n_estimators=500,
            learning_rate=0.05, max_depth=3, subsample=0.9,
        )
        model.fit(X_train, y_train)
    elif model_key == "07":
        from xgboost import XGBRegressor
        prefix = "07_XGBoost"
        title = "XGBoost Cross-Building"
        model = XGBRegressor(
            random_state=SEED, n_estimators=600,
            learning_rate=0.05, max_depth=4,
            subsample=0.9, colsample_bytree=0.9,
            objective="reg:squarederror",
        )
        model.fit(X_train, y_train, verbose=False)
    else:
        raise ValueError(f"Unknown model_key: {model_key}")

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_metrics = calc_metrics(y_train, y_train_pred)
    test_metrics = calc_metrics(y_test, y_test_pred)

    save_prediction_csv(y_test, y_test_pred, output_dir, prefix)
    save_metrics_csv(train_metrics, test_metrics, output_dir, prefix)
    save_prediction_plot(y_test, y_test_pred, output_dir, prefix, title)

    return prefix, train_metrics, test_metrics


# ── Main ────────────────────────────────────────────────────────
def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Cross-building generalization: train on Building 1, test on Building 2."
    )
    parser.add_argument(
        "--interval", choices=list(INTERVAL_MAP.keys()) + ["all"], default="10",
        help="Time interval in minutes (1, 5, 10, 30, 60, or 'all'). Default: 10.",
    )
    parser.add_argument(
        "--train_data", default=None,
        help="Override train data path (Building 1).",
    )
    parser.add_argument(
        "--test_data", default=None,
        help="Override test data path (Building 2).",
    )
    parser.add_argument(
        "--output_dir", default=None,
        help="Output directory. Default: output_cross_building_<interval>.",
    )
    parser.add_argument(
        "--max_rows", type=int, default=None,
        help="Maximum rows to use. -1 for all.",
    )
    parser.add_argument(
        "--models", default="01,02,03,04,05,06,07",
        help="Comma-separated model keys to run. Default: all.",
    )
    parser.add_argument(
        "--window_size", type=int, default=60,
        help="Window size for sequence models (01-03). Default: 60.",
    )
    parser.add_argument(
        "--batch_size", type=int, default=128,
        help="Batch size for sequence models. Default: 128.",
    )
    parser.add_argument(
        "--epochs", type=int, default=40,
        help="Epochs for sequence models. Default: 40.",
    )
    parser.add_argument(
        "--verbose", type=int, default=1,
        help="Verbosity level. Default: 1.",
    )
    return parser


def print_summary(results, interval):
    """Print a formatted comparison table."""
    print(f"\n{'='*90}")
    print(f"  Cross-Building Generalization Results (Interval: {interval} min)")
    print(f"  Train: Building 1 | Test: Building 2")
    print(f"{'='*90}")
    header = "{:<18} {:>10} {:>10} {:>10} {:>10} {:>10}".format(
        "Model", "MAE", "RMSE", "MAPE", "CVRMSE", "R2"
    )
    print(header)
    print("-" * 90)

    for prefix, train_m, test_m in sorted(results, key=lambda x: x[2].get("RMSE", float("inf"))):
        line = "{:<18} {:>10.4f} {:>10.4f} {:>10.2f} {:>10.2f} {:>10.4f}".format(
            prefix,
            test_m["MAE"], test_m["RMSE"], test_m["MAPE"],
            test_m["CVRMSE"], test_m["R2"],
        )
        print(line)
    print("-" * 90)


def run_single_interval(interval, args):
    """Run cross-building validation for a single time interval."""
    model_keys = [k.strip() for k in args.models.split(",")]

    train_path_default, test_path_default = INTERVAL_MAP[interval]
    train_path = args.train_data or str(train_path_default)
    test_path = args.test_data or str(test_path_default)

    if not Path(train_path).exists():
        print(f"\n[{interval}min] Skip: train data not found: {train_path}")
        return []
    if not Path(test_path).exists():
        print(f"\n[{interval}min] Skip: test data not found: {test_path}")
        return []

    output_dir = args.output_dir or f"output_cross_building_{interval}"
    output_dir = ensure_output_dir(output_dir)

    max_rows = None if args.max_rows is not None and args.max_rows <= 0 else args.max_rows

    print(f"\n{'='*70}")
    print(f"  Cross-Building Validation: {interval} min")
    print(f"  Train (Building 1): {train_path}")
    print(f"  Test  (Building 2): {test_path}")
    print(f"  Output: {output_dir}")
    print(f"{'='*70}")

    train_df, _ = load_base_dataframe(train_path, max_rows=max_rows)
    test_df, _ = load_base_dataframe(test_path, max_rows=max_rows)
    print(f"Train rows: {len(train_df)}, Test rows: {len(test_df)}")

    results = []

    for model_key in model_keys:
        print(f"\n{'─'*60}")
        print(f"  [{interval}min] Running Model: {model_key}")
        print(f"{'─'*60}")

        try:
            if model_key in ("01", "02", "03"):
                prefix, train_m, test_m = run_sequence_model_cross(
                    model_key, train_df, test_df, output_dir,
                    window_size=args.window_size,
                    batch_size=args.batch_size,
                    epochs=args.epochs,
                    verbose=args.verbose,
                )
            elif model_key in ("04", "05", "06", "07"):
                prefix, train_m, test_m = run_ensemble_model_cross(
                    model_key, train_df, test_df, output_dir,
                )
            else:
                print(f"Unknown model key: {model_key}, skipping.")
                continue

            results.append((prefix, train_m, test_m))
            print(f"  Train: RMSE={train_m['RMSE']:.4f}, R2={train_m['R2']:.4f}")
            print(f"  Test:  RMSE={test_m['RMSE']:.4f}, R2={test_m['R2']:.4f}")

        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()

    if results:
        print_summary(results, interval)

        # Save summary CSV
        rows = []
        for prefix, train_m, test_m in results:
            rows.append({
                "Model": prefix,
                "Interval": interval,
                "Train_MAE": train_m["MAE"], "Train_RMSE": train_m["RMSE"],
                "Train_MAPE": train_m["MAPE"], "Train_CVRMSE": train_m["CVRMSE"],
                "Train_R2": train_m["R2"],
                "Test_MAE": test_m["MAE"], "Test_RMSE": test_m["RMSE"],
                "Test_MAPE": test_m["MAPE"], "Test_CVRMSE": test_m["CVRMSE"],
                "Test_R2": test_m["R2"],
            })
        summary_df = pd.DataFrame(rows)
        summary_path = os.path.join(output_dir, "cross_building_summary.csv")
        summary_df.to_csv(summary_path, index=False)
        print(f"Summary saved to: {summary_path}")

    return results


def main():
    args = build_arg_parser().parse_args()

    if args.interval == "all":
        intervals = list(INTERVAL_MAP.keys())
    else:
        intervals = [args.interval]

    all_results = []
    for interval in intervals:
        # When running 'all', each interval gets its own output dir
        if args.interval == "all":
            args.output_dir = None  # Reset so each interval auto-generates its dir
        results = run_single_interval(interval, args)
        all_results.extend(results)

    # When running all intervals, also save a combined summary
    if args.interval == "all" and all_results:
        combined_dir = ensure_output_dir("output_cross_building_all")
        rows = []
        for prefix, train_m, test_m in all_results:
            rows.append({
                "Model": prefix,
                "Train_MAE": train_m["MAE"], "Train_RMSE": train_m["RMSE"],
                "Train_MAPE": train_m["MAPE"], "Train_CVRMSE": train_m["CVRMSE"],
                "Train_R2": train_m["R2"],
                "Test_MAE": test_m["MAE"], "Test_RMSE": test_m["RMSE"],
                "Test_MAPE": test_m["MAPE"], "Test_CVRMSE": test_m["CVRMSE"],
                "Test_R2": test_m["R2"],
            })
        combined_df = pd.DataFrame(rows)
        combined_path = os.path.join(combined_dir, "cross_building_all_summary.csv")
        combined_df.to_csv(combined_path, index=False)
        print(f"\nCombined summary saved to: {combined_path}")

    print("\nAll done.")


if __name__ == "__main__":
    main()
