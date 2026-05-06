import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import optuna
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
OPTUNA_ROOT = REPO_ROOT / "optuna"

MODEL_CONFIGS = {
    "01": {
        "label": "01_CNN_LSTM",
        "path": REPO_ROOT / "models" / "01_CNN+LSTM.py",
    },
    "02": {
        "label": "02_CNN_GRU",
        "path": REPO_ROOT / "models" / "02_CNN+GRU.py",
    },
    "03": {
        "label": "03_LSTM_GRU",
        "path": REPO_ROOT / "models" / "03_LSTM+GRU.py",
    },
}

WINDOW_CHOICES = [12, 24, 48, 60, 72, 120, 144]
BATCH_CHOICES = [16, 32, 64, 128, 256]
EPOCH_CHOICES = [20, 40, 60]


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


def suggest_params(model_key, trial):
    common = {
        "window_size": trial.suggest_categorical("window_size", WINDOW_CHOICES),
        "batch_size": trial.suggest_categorical("batch_size", BATCH_CHOICES),
        "epochs": trial.suggest_categorical("epochs", EPOCH_CHOICES),
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 3e-3, log=True),
        "early_stopping_patience": trial.suggest_int("early_stopping_patience", 6, 12),
        "lr_patience": trial.suggest_int("lr_patience", 2, 4),
    }
    if model_key == "01":
        common.update(
            {
                "conv_filters": trial.suggest_categorical("conv_filters", [16, 32, 48, 64]),
                "kernel_size": trial.suggest_categorical("kernel_size", [3, 5, 7]),
                "pool_size": trial.suggest_categorical("pool_size", [2, 3]),
                "lstm_units_1": trial.suggest_categorical("lstm_units_1", [32, 48, 64, 96, 128]),
                "lstm_units_2": trial.suggest_categorical("lstm_units_2", [16, 24, 32, 48, 64]),
                "dropout": trial.suggest_float("dropout", 0.0, 0.4),
                "clipnorm": trial.suggest_categorical("clipnorm", [0.5, 1.0, 2.0]),
            }
        )
    elif model_key == "02":
        common.update(
            {
                "conv_filters_1": trial.suggest_categorical("conv_filters_1", [16, 32, 48, 64]),
                "conv_filters_2": trial.suggest_categorical("conv_filters_2", [32, 64, 96]),
                "conv_filters_3": trial.suggest_categorical("conv_filters_3", [32, 64, 96]),
                "kernel_size": trial.suggest_categorical("kernel_size", [3, 5, 7, 8]),
                "pool_size": trial.suggest_categorical("pool_size", [2, 3]),
                "gru_units": trial.suggest_categorical("gru_units", [16, 32, 64, 96, 128]),
                "dropout": trial.suggest_float("dropout", 0.0, 0.3),
            }
        )
    elif model_key == "03":
        common.update(
            {
                "lstm_units_1": trial.suggest_categorical("lstm_units_1", [16, 32, 48, 64, 96]),
                "lstm_units_2": trial.suggest_categorical("lstm_units_2", [8, 16, 24, 32, 48, 64]),
                "gru_units": trial.suggest_categorical("gru_units", [8, 16, 24, 32, 48, 64]),
                "dropout": trial.suggest_float("dropout", 0.0, 0.3),
                "clipnorm": trial.suggest_categorical("clipnorm", [0.5, 1.0, 2.0]),
                "loss": trial.suggest_categorical("loss", ["mse", "huber"]),
            }
        )
    return common


def make_objective(model_key, module, data_path, max_rows, output_dir, train_ratio, validation_split):
    def objective(trial):
        params = suggest_params(model_key, trial)
        try:
            results = module.train_and_evaluate(
                data_path=data_path,
                output_dir=str(output_dir),
                max_rows=max_rows,
                save_outputs=False,
                verbose=0,
                train_ratio=train_ratio,
                validation_split=validation_split,
                **params,
            )
            trial.set_user_attr("train_rmse", results["train_metrics"]["RMSE"])
            trial.set_user_attr("val_rmse", results["val_metrics"]["RMSE"])
            trial.set_user_attr("test_rmse", results["test_metrics"]["RMSE"])
            trial.set_user_attr("test_r2", results["test_metrics"]["R2"])
            return results["val_metrics"]["RMSE"]
        except Exception as exc:
            trial.set_user_attr("failed", True)
            trial.set_user_attr("error", str(exc))
            return float("inf")

    return objective


def save_study_outputs(study, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    trials_df = study.trials_dataframe()
    trials_df.to_csv(output_dir / "trials.csv", index=False)

    completed_trials = [trial for trial in study.trials if trial.value is not None and np.isfinite(trial.value)]
    best_params = None
    if completed_trials:
        best_params = {
            "best_trial": study.best_trial.number,
            "best_value": study.best_value,
            "best_params": study.best_params,
        }
    with open(output_dir / "best_params.json", "w", encoding="utf-8") as fp:
        json.dump(best_params, fp, indent=2, ensure_ascii=False)

    summary = {
        "study_name": study.study_name,
        "direction": study.direction.name,
        "n_trials": len(study.trials),
        "completed_trials": len(completed_trials),
        "best_value": study.best_value if completed_trials else None,
        "best_trial": study.best_trial.number if completed_trials else None,
    }
    with open(output_dir / "study_summary.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Tune sequence models 01/02/03 with Optuna.")
    parser.add_argument("--model", choices=MODEL_CONFIGS.keys(), required=True, help="Model id: 01, 02, or 03.")
    parser.add_argument("--data", default=None, help="Path to input xlsx file.")
    parser.add_argument("--max_rows", type=int, default=None, help="Maximum rows. Use -1 for all rows.")
    parser.add_argument("--trials", type=int, default=30, help="Number of Optuna trials.")
    parser.add_argument("--timeout", type=int, default=None, help="Optional timeout in seconds.")
    parser.add_argument("--study_name", default=None, help="Custom Optuna study name.")
    parser.add_argument("--train_ratio", type=float, default=0.8, help="Train/test split ratio.")
    parser.add_argument("--validation_split", type=float, default=0.1, help="Validation split from the training set.")
    return parser


def main():
    args = build_arg_parser().parse_args()
    model_info, module = load_model_module(args.model)
    max_rows = None if args.max_rows is not None and args.max_rows <= 0 else args.max_rows

    output_dir = OPTUNA_ROOT / model_info["label"]
    output_dir.mkdir(parents=True, exist_ok=True)

    study_name = args.study_name or f"{model_info['label']}_study"
    storage_path = output_dir / f"{study_name}.db"
    study = optuna.create_study(
        study_name=study_name,
        storage=f"sqlite:///{storage_path.as_posix()}",
        direction="minimize",
        load_if_exists=True,
    )
    study.optimize(
        make_objective(
            model_key=args.model,
            module=module,
            data_path=args.data,
            max_rows=max_rows,
            output_dir=output_dir,
            train_ratio=args.train_ratio,
            validation_split=args.validation_split,
        ),
        n_trials=args.trials,
        timeout=args.timeout,
    )
    save_study_outputs(study, output_dir)

    print(f"Model      : {model_info['label']}")
    print(f"Study      : {study.study_name}")
    print(f"Best RMSE  : {study.best_value}")
    print(f"Best Params: {study.best_params}")
    print(f"Results dir: {output_dir}")


if __name__ == "__main__":
    main()
