import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
SENSOR_FEATURE_COLS = ["Tout", "Tin", "RH"]
TIME_FEATURE_COLS = [
    "hour_sin",
    "hour_cos",
    "minute_sin",
    "minute_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
]
FEATURE_COLS = SENSOR_FEATURE_COLS + TIME_FEATURE_COLS
SEQUENCE_FEATURE_COLS = FEATURE_COLS
TARGET_COL = "Load"
DEFAULT_DATA_FILE = "data_10_with_time_features.xlsx"
DEFAULT_MAX_ROWS = None

def get_feature_cols(data_path=None):
    return ["Tout", "Tin", "RH"] + TIME_FEATURE_COLS



def resolve_data_path(user_path=None):
    if user_path and os.path.exists(user_path):
        return user_path

    if os.path.exists(DEFAULT_DATA_FILE):
        return DEFAULT_DATA_FILE
    legacy_default = "data_1.xlsx"
    if os.path.exists(legacy_default):
        return legacy_default
    raise FileNotFoundError(f"{DEFAULT_DATA_FILE} not found. Please provide a valid xlsx file path.")


def load_base_dataframe(data_path=None, max_rows=DEFAULT_MAX_ROWS, interpolate_nans=True):
    resolved_path = resolve_data_path(data_path)
    raw_df = pd.read_excel(resolved_path)
    
    df = raw_df.iloc[:, :5].copy()
    df.columns = ["Date", "Tout", "Tin", "RH", "Load"]
    
    if "Ts" in raw_df.columns and "Tr" in raw_df.columns:
        df["Ts"] = raw_df["Ts"].values
        df["Tr"] = raw_df["Tr"].values
        

    if interpolate_nans:
        for col in df.columns:
            if col != "Date":
                df[col] = pd.to_numeric(df[col], errors='coerce')
                df[col] = df[col].interpolate(method='linear', limit_direction='both')
    df = df.dropna().copy()

    # 滑动平均平滑：消除10分钟数据的脉冲式波动噪声
    SMOOTH_WINDOW = 3  # 窗口=3，等效30分钟平滑
    for col in ["Tout", "Tin", "RH", "Load"]:
        if col in df.columns:
            df[col] = df[col].rolling(window=SMOOTH_WINDOW, min_periods=1, center=True).mean()

    # 异常值截断（Winsorize）：用IQR方法将极端Load值截断到合理范围
    # 只截断Load列，Tout/Tin/RH是真实物理量不截断
    if "Load" in df.columns:
        Q1 = df["Load"].quantile(0.25)
        Q3 = df["Load"].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = max(0.0, Q1 - 1.5 * IQR)  # Load不能为负
        upper_bound = Q3 + 1.5 * IQR
        df["Load"] = df["Load"].clip(lower=lower_bound, upper=upper_bound)

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    if df["Date"].isna().any():
        invalid_count = int(df["Date"].isna().sum())
        raise ValueError(f"Failed to parse {invalid_count} timestamps from the Date column.")

    dt = df["Date"].dt
    df["month"] = dt.month
    df["hour"] = dt.hour
    df["minute"] = dt.minute
    df["dayofweek"] = dt.dayofweek
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(np.float32)

    df["month_sin"] = np.sin(2 * np.pi * (df["month"] - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (df["month"] - 1) / 12)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["minute_sin"] = np.sin(2 * np.pi * df["minute"] / 60)
    df["minute_cos"] = np.cos(2 * np.pi * df["minute"] / 60)
    df["dow_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7)

    if max_rows is not None:
        df = df.head(max_rows).copy()
    return df, resolved_path


def build_lag_feature_dataset(df, feature_cols, target_col, lag_steps=60):
    base = df[feature_cols + [target_col]].copy()

    current_feature_cols = feature_cols
    sensor_cols_to_lag = [c for c in feature_cols if c not in TIME_FEATURE_COLS]
    sensor_lag_cols = {
        f"{col}_lag_{lag}": base[col].shift(lag)
        for col in sensor_cols_to_lag
        for lag in range(1, lag_steps + 1)
        if col in base.columns
    }
    load_lag_cols = {
        f"{target_col}_lag_{lag}": base[target_col].shift(lag)
        for lag in range(1, lag_steps + 1)
    }

    X = pd.concat(
        [
            base[current_feature_cols],
            pd.DataFrame(sensor_lag_cols, index=base.index),
            pd.DataFrame(load_lag_cols, index=base.index),
        ],
        axis=1,
    )
    y = base[target_col].copy()

    valid_mask = X.notna().all(axis=1)
    X = X.loc[valid_mask].copy()
    y = y.loc[valid_mask].copy()
    return X, y


def ensure_output_dir(output_dir="output_excel"):
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def split_train_test_time_series(X, y, train_ratio=0.8):
    split_idx = int(len(X) * train_ratio)
    if split_idx <= 0 or split_idx >= len(X):
        raise ValueError("train_ratio results in an empty train or test split.")
    return X[:split_idx], X[split_idx:], y[:split_idx], y[split_idx:]


def calc_metrics(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    nonzero_mask = np.abs(y_true) > 1e-6
    if np.any(nonzero_mask):
        mape = np.mean(np.abs((y_true[nonzero_mask] - y_pred[nonzero_mask]) / y_true[nonzero_mask])) * 100.0
    else:
        mape = np.nan
    cvrmse = (rmse / (np.mean(np.abs(y_true)) + 1e-8)) * 100.0
    r2 = r2_score(y_true, y_pred)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "CVRMSE": cvrmse, "R2": r2}


def save_metrics_csv(train_metrics, test_metrics, output_dir, prefix):
    pd.DataFrame(
        {
            "Split": ["Train", "Test"],
            "MAE": [train_metrics["MAE"], test_metrics["MAE"]],
            "RMSE": [train_metrics["RMSE"], test_metrics["RMSE"]],
            "MAPE": [train_metrics["MAPE"], test_metrics["MAPE"]],
            "CVRMSE": [train_metrics["CVRMSE"], test_metrics["CVRMSE"]],
            "R2": [train_metrics["R2"], test_metrics["R2"]],
        }
    ).to_csv(os.path.join(output_dir, f"{prefix}_metrics.csv"), index=False)


def save_prediction_csv(y_true, y_pred, output_dir, prefix):
    pd.DataFrame(
        {
            "Actual": np.asarray(y_true).reshape(-1),
            "Predicted": np.asarray(y_pred).reshape(-1),
        }
    ).to_csv(os.path.join(output_dir, f"{prefix}_results.csv"), index=False)


def save_prediction_plot(y_true, y_pred, output_dir, prefix, title):
    plot_points = min(500, len(y_true))
    actual_plot = np.asarray(y_true).reshape(-1)[-plot_points:]
    pred_plot = np.asarray(y_pred).reshape(-1)[-plot_points:]

    plt.figure(figsize=(12, 5))
    plt.plot(actual_plot, label="Actual")
    plt.plot(pred_plot, label="Predicted", linestyle="--")
    plt.title(f"{title} (Last {len(actual_plot)} Samples)")
    plt.xlabel("Sample")
    plt.ylabel("Load")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{prefix}_result.png"), dpi=150)
    plt.close()
