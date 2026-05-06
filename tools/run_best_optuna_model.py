import argparse
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SCRIPT_PATH = Path(__file__).resolve()


def resolve_repo_root():
    direct_parent = SCRIPT_PATH.parent
    if (direct_parent / "models").exists():
        return direct_parent
    if (direct_parent.parent / "models").exists():
        return direct_parent.parent
    return direct_parent


REPO_ROOT = resolve_repo_root()
MODELS_ROOT = REPO_ROOT / "models" if (REPO_ROOT / "models").exists() else REPO_ROOT
OPTUNA_ROOT = REPO_ROOT / "optuna"

MODEL_CONFIGS = {
    "01": {
        "label": "01_CNN_LSTM",
        "path": MODELS_ROOT / "01_CNN+LSTM.py",
        "prefix": "01_CNN_LSTM",
    },
    "02": {
        "label": "02_CNN_GRU",
        "path": MODELS_ROOT / "02_CNN+GRU.py",
        "prefix": "02_CNN_GRU",
    },
    "03": {
        "label": "03_LSTM_GRU",
        "path": MODELS_ROOT / "03_LSTM+GRU.py",
        "prefix": "03_LSTM_GRU",
    },
}


def load_model_module(model_key):
    model_info = MODEL_CONFIGS[model_key]
    models_dir = str(model_info["path"].parent)
    if models_dir not in sys.path:
        sys.path.insert(0, models_dir)
    spec = importlib.util.spec_from_file_location(model_info["label"], model_info["path"])
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load module for model {model_key} from {model_info['path']}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return model_info, module


def load_best_params(best_params_path):
    with open(best_params_path, "r", encoding="utf-8") as fp:
        payload = json.load(fp)
    if not payload or "best_params" not in payload or not payload["best_params"]:
        raise ValueError(f"No best_params found in {best_params_path}")
    return payload["best_params"]


def load_baseline_metrics(metrics_path):
    df = pd.read_csv(metrics_path)
    if "Split" not in df.columns:
        raise ValueError(f"Baseline metrics file missing Split column: {metrics_path}")
    test_row = df.loc[df["Split"].astype(str).str.lower() == "test"]
    if test_row.empty:
        raise ValueError(f"Baseline metrics file missing Test row: {metrics_path}")
    return test_row.iloc[0].to_dict()


def save_comparison_table(output_dir, baseline_metrics, tuned_metrics):
    rows = []
    for metric in ["MAE", "RMSE", "MAPE", "CVRMSE", "R2"]:
        baseline_value = float(baseline_metrics[metric])
        tuned_value = float(tuned_metrics[metric])
        rows.append(
            {
                "Metric": metric,
                "Baseline": baseline_value,
                "Tuned": tuned_value,
                "Delta": tuned_value - baseline_value,
            }
        )
    comparison_df = pd.DataFrame(rows)
    comparison_df.to_csv(output_dir / "baseline_vs_tuned_metrics.csv", index=False)
    return comparison_df


def save_comparison_plot(output_dir, comparison_df, model_label):
    metrics = ["MAE", "RMSE", "MAPE", "CVRMSE", "R2"]
    plot_df = comparison_df.set_index("Metric").loc[metrics]
    x = np.arange(len(metrics))
    width = 0.35

    plt.figure(figsize=(10, 5))
    plt.bar(x - width / 2, plot_df["Baseline"].values, width=width, label="Baseline")
    plt.bar(x + width / 2, plot_df["Tuned"].values, width=width, label="Tuned")
    plt.xticks(x, metrics)
    plt.title(f"{model_label} Baseline vs Tuned Metrics")
    plt.ylabel("Metric Value")
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "baseline_vs_tuned_metrics.png", dpi=150)
    plt.close()


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Run a model once with Optuna best params and compare to baseline.")
    parser.add_argument("--model", choices=MODEL_CONFIGS.keys(), required=True, help="Model id: 01, 02, or 03.")
    parser.add_argument("--data", required=True, help="Path to input xlsx file.")
    parser.add_argument("--best_params", default=None, help="Path to best_params.json. Defaults to optuna/<model>/best_params.json.")
    parser.add_argument("--baseline_metrics", required=True, help="Path to the baseline metrics csv to compare against.")
    parser.add_argument("--window_size", type=int, default=None, help="Optional fixed window size. Overrides best_params if provided.")
    parser.add_argument("--max_rows", type=int, default=None, help="Maximum rows. Use -1 for all rows.")
    parser.add_argument("--run_name", default="best_run", help="Name of the tuned run output folder.")
    return parser


def main():
    args = build_arg_parser().parse_args()
    model_info, module = load_model_module(args.model)
    best_params_path = Path(args.best_params) if args.best_params else OPTUNA_ROOT / model_info["label"] / "best_params.json"
    best_params = load_best_params(best_params_path)
    if args.window_size is not None:
        best_params["window_size"] = args.window_size
    baseline_metrics = load_baseline_metrics(Path(args.baseline_metrics))

    model_optuna_dir = OPTUNA_ROOT / model_info["label"]
    output_dir = model_optuna_dir / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    max_rows = None if args.max_rows is not None and args.max_rows <= 0 else args.max_rows
    results = module.train_and_evaluate(
        data_path=args.data,
        output_dir=str(output_dir),
        max_rows=max_rows,
        save_outputs=True,
        verbose=1,
        **best_params,
    )

    comparison_df = save_comparison_table(output_dir, baseline_metrics, results["test_metrics"])
    save_comparison_plot(output_dir, comparison_df, model_info["label"])

    with open(output_dir / "used_best_params.json", "w", encoding="utf-8") as fp:
        json.dump(best_params, fp, indent=2, ensure_ascii=False)

    print(f"Model        : {model_info['label']}")
    print(f"Data         : {args.data}")
    print(f"Best params  : {best_params_path}")
    print(f"Baseline csv : {args.baseline_metrics}")
    print(f"Output dir   : {output_dir}")
    print("Baseline Test Metrics:", baseline_metrics)
    print("Tuned Test Metrics   :", results["test_metrics"])


if __name__ == "__main__":
    main()
