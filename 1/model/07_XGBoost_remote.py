import argparse

import numpy as np
from xgboost import XGBRegressor

from model_utils import (
    DEFAULT_MAX_ROWS,
    FEATURE_COLS,
    get_feature_cols,
    TARGET_COL,
    build_lag_feature_dataset,
    calc_metrics,
    ensure_output_dir,
    load_base_dataframe,
    save_metrics_csv,
    save_prediction_csv,
    save_prediction_plot,
    split_train_test_time_series,
)


SEED = 42

def main():
    parser = argparse.ArgumentParser(description="Remote training for XGBoost model.")
    parser.add_argument("--data", default=None, help="Path to input xlsx file.")
    parser.add_argument("--output_dir", default="output_excel", help="Output directory.")
    parser.add_argument(
        "--max_rows",
        type=int,
        default=DEFAULT_MAX_ROWS,
        help="Maximum number of rows to use. Use -1 for all rows.",
    )
    parser.add_argument("--window_size", type=int, default=60, help="Window size")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("--epochs", type=int, default=40, help="Epochs")
    args = parser.parse_args()
    global WINDOW_SIZE, BATCH_SIZE, EPOCHS
    WINDOW_SIZE = args.window_size
    BATCH_SIZE = args.batch_size
    EPOCHS = args.epochs

    np.random.seed(SEED)
    output_dir = ensure_output_dir(args.output_dir)

    max_rows = None if args.max_rows is not None and args.max_rows <= 0 else args.max_rows
    df, data_path = load_base_dataframe(args.data, max_rows=max_rows)
    X, y = build_lag_feature_dataset(df, get_feature_cols(data_path), TARGET_COL, lag_steps=args.window_size)
    X_train, X_test, y_train, y_test = split_train_test_time_series(X, y, train_ratio=0.8)

    model = XGBRegressor(
        random_state=SEED,
        n_estimators=600,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
    )
    model.fit(X_train, y_train, verbose=False)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_metrics = calc_metrics(y_train, y_train_pred)
    test_metrics = calc_metrics(y_test, y_test_pred)

    print(f"Data file: {data_path}")
    print(f"Raw rows used: {len(df)}")
    print(f"Effective samples after lag: {len(X)}")
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
    print("Train Metrics:", train_metrics)
    print("Test Metrics :", test_metrics)

    prefix = "07_XGBoost"
    save_prediction_csv(y_test, y_test_pred, output_dir, prefix)
    save_metrics_csv(train_metrics, test_metrics, output_dir, prefix)
    save_prediction_plot(y_test, y_test_pred, output_dir, prefix, "XGBoost Prediction Results")
    model.save_model(f"{output_dir}/{prefix}_model.json")
    print(f"Done. Outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
