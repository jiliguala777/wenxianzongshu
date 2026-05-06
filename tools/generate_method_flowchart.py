from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib import font_manager, rcParams


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "figures"
OUTPUT_PATH = OUTPUT_DIR / "method_flowchart.png"


def setup_font():
    preferred_fonts = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "Arial Unicode MS",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in preferred_fonts:
        if name in available:
            rcParams["font.sans-serif"] = [name]
            break
    rcParams["axes.unicode_minus"] = False


def add_box(ax, center, width, height, title, lines, facecolor):
    x, y = center
    left = x - width / 2
    bottom = y - height / 2
    patch = FancyBboxPatch(
        (left, bottom),
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1.8,
        edgecolor="#2f3e46",
        facecolor=facecolor,
    )
    ax.add_patch(patch)
    text = title + "\n" + "\n".join(lines)
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=10,
        color="#1f2933",
        linespacing=1.35,
    )


def add_arrow(ax, start, end):
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=16,
        linewidth=1.8,
        color="#3a506b",
        shrinkA=8,
        shrinkB=8,
    )
    ax.add_patch(arrow)


def main():
    setup_font()
    OUTPUT_DIR.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(16, 10))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    w_main = 0.24
    h_main = 0.10
    h_model = 0.12

    data_acq = (0.5, 0.92)
    dataset_build = (0.5, 0.80)
    data_process = (0.5, 0.68)
    model_build = (0.5, 0.54)
    hybrid = (0.28, 0.38)
    ensemble = (0.72, 0.38)
    train = (0.5, 0.23)
    split = (0.28, 0.11)
    optuna = (0.72, 0.11)
    same_building = (0.35, 0.01)
    cross_building = (0.65, 0.01)

    add_box(
        ax,
        data_acq,
        w_main,
        h_main,
        "数据获取",
        ["建筑1分钟级实测数据", "建筑2分钟级实测数据"],
        "#dceefb",
    )
    add_box(
        ax,
        dataset_build,
        w_main,
        h_main,
        "数据集构建",
        ["构建 1/5/10/30/60 min", "多时间尺度数据集"],
        "#e7f6e7",
    )
    add_box(
        ax,
        data_process,
        w_main,
        h_main,
        "数据处理",
        ["时间排序与清洗", "特征工程与时间编码"],
        "#fff3cd",
    )
    add_box(
        ax,
        model_build,
        w_main,
        h_main,
        "模型建立",
        ["7个模型", "分为两类方法"],
        "#fde2e4",
    )
    add_box(
        ax,
        hybrid,
        0.24,
        h_model,
        "混合深度学习模型",
        ["CNN+LSTM", "CNN+GRU", "LSTM+GRU"],
        "#f8d7da",
    )
    add_box(
        ax,
        ensemble,
        0.24,
        h_model,
        "先进集成学习模型",
        ["GBDT", "XGBoost", "LightGBM", "CatBoost"],
        "#d8ecff",
    )
    add_box(
        ax,
        train,
        w_main,
        h_main,
        "模型训练",
        ["统一输入特征", "固定时间窗口训练"],
        "#efe1ff",
    )
    add_box(
        ax,
        split,
        0.24,
        h_main,
        "数据集划分",
        ["按时间顺序划分", "训练集 / 验证集 / 测试集"],
        "#dff3e3",
    )
    add_box(
        ax,
        optuna,
        0.24,
        h_main,
        "超参数优化",
        ["Optuna优化", "固定窗口下搜索参数"],
        "#ffe5b4",
    )
    add_box(
        ax,
        same_building,
        0.26,
        h_main,
        "同建筑预测性能分析",
        ["建筑1训练与测试", "比较不同模型预测结果"],
        "#d9f0ff",
    )
    add_box(
        ax,
        cross_building,
        0.26,
        h_main,
        "跨建筑泛化验证",
        ["建筑1训练，建筑2测试", "分析模型泛化性与鲁棒性"],
        "#ffe6ea",
    )

    add_arrow(ax, (0.5, 0.87), (0.5, 0.85))
    add_arrow(ax, (0.5, 0.75), (0.5, 0.73))
    add_arrow(ax, (0.5, 0.63), (0.5, 0.59))
    add_arrow(ax, (0.43, 0.49), (0.33, 0.44))
    add_arrow(ax, (0.57, 0.49), (0.67, 0.44))
    add_arrow(ax, (0.28, 0.32), (0.46, 0.27))
    add_arrow(ax, (0.72, 0.32), (0.54, 0.27))
    add_arrow(ax, (0.43, 0.18), (0.33, 0.15))
    add_arrow(ax, (0.57, 0.18), (0.67, 0.15))
    add_arrow(ax, (0.28, 0.06), (0.35, 0.05))
    add_arrow(ax, (0.72, 0.06), (0.65, 0.05))

    ax.text(
        0.5,
        0.975,
        "论文方法流程图",
        ha="center",
        va="center",
        fontsize=18,
        weight="bold",
        color="#102a43",
    )

    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
