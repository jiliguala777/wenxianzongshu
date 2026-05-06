from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
METRICS = ["MAE", "RMSE", "MAPE", "CVRMSE", "R2"]


def collect_test_metrics(folder: Path) -> pd.DataFrame:
    rows = []
    for metrics_file in sorted(folder.glob("*_metrics.csv")):
        df = pd.read_csv(metrics_file)
        test_row = df.loc[df["Split"].astype(str).str.lower() == "test"]
        if test_row.empty:
            continue
        row = test_row.iloc[0][METRICS].to_dict()
        row["Model"] = metrics_file.name.replace("_metrics.csv", "")
        rows.append(row)
    if not rows:
        raise ValueError(f"No metrics rows found in {folder}")
    result = pd.DataFrame(rows)[["Model"] + METRICS]
    return result


def plot_metrics_comparison(df: pd.DataFrame, folder: Path) -> None:
    models = df["Model"].tolist()
    x = np.arange(len(models))
    width = 0.15
    colors = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#b07aa1"]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for idx, metric in enumerate(METRICS):
        ax = axes[idx]
        values = df[metric].to_numpy(dtype=float)
        bars = ax.bar(x, values, color=colors[idx], edgecolor="#333333", linewidth=0.6)
        ax.set_title(metric, fontsize=12, weight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=35, ha="right", fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=0,
            )

    axes[5].axis("off")
    axes[5].text(
        0.5,
        0.5,
        "Model Metrics Comparison\n(01-07, Test Set)",
        ha="center",
        va="center",
        fontsize=16,
        weight="bold",
        color="#203040",
    )

    fig.suptitle(f"Model Metrics Comparison (01-07)\n{folder.name}", fontsize=18, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    df.to_csv(folder / "model_metrics_comparison_01_07.csv", index=False)
    fig.savefig(folder / "model_metrics_comparison_01_07.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    target_folders = [
        REPO_ROOT / "output_excel1_with_time_features_final",
        REPO_ROOT / "output_excel5_with_time_features_final",
        REPO_ROOT / "output_excel10_with_time_features_final",
        REPO_ROOT / "output_excel30_with_time_features_final",
        REPO_ROOT / "output_excel60_with_time_features",
    ]

    for folder in target_folders:
        if not folder.exists():
            print(f"Skip missing folder: {folder}")
            continue
        df = collect_test_metrics(folder)
        plot_metrics_comparison(df, folder)
        print(f"Generated comparison chart in: {folder}")


if __name__ == "__main__":
    main()
