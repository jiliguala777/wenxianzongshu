"""
Radar chart: 7 models performance comparison on 1-min data
- Hybrid Deep Learning: solid line + circle markers
- Gradient Boosting Tree: dashed line + square markers
- Min-Max normalized (1 = best performance)
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['mathtext.fontset'] = 'stix'

# ========== 1-min results (from result.log) ==========
models = {
    'LSTM+GRU':  {'MAE': 0.083643, 'RMSE': 0.107640, 'MAPE': 2.864383, 'CVRMSE': 2.694638, 'R2': 0.992865},
    'CNN+LSTM':  {'MAE': 0.162527, 'RMSE': 0.190873, 'MAPE': 5.912845, 'CVRMSE': 4.778301, 'R2': 0.977564},
    'CNN+GRU':   {'MAE': 0.131057, 'RMSE': 0.163597, 'MAPE': 4.693242, 'CVRMSE': 4.095456, 'R2': 0.983518},
    'CatBoost':  {'MAE': 0.101491, 'RMSE': 0.136010, 'MAPE': 3.435042, 'CVRMSE': 3.404845, 'R2': 0.988608},
    'XGBoost':   {'MAE': 0.098853, 'RMSE': 0.130158, 'MAPE': 3.429125, 'CVRMSE': 3.258356, 'R2': 0.989567},
    'LightGBM':  {'MAE': 0.088992, 'RMSE': 0.117902, 'MAPE': 2.965077, 'CVRMSE': 2.951532, 'R2': 0.991440},
    'GBDT':      {'MAE': 0.174981, 'RMSE': 0.198033, 'MAPE': 6.347065, 'CVRMSE': 5.493404, 'R2': 0.972821},
}

dl_models = ['LSTM+GRU', 'CNN+LSTM', 'CNN+GRU']
tree_models = ['CatBoost', 'XGBoost', 'LightGBM', 'GBDT']

metrics = ['MAE', 'RMSE', 'MAPE', 'CVRMSE', 'R\u00b2']
metric_keys = ['MAE', 'RMSE', 'MAPE', 'CVRMSE', 'R2']

# lower_is_better: True = smaller value is better
lower_is_better = [True, True, True, True, False]

# ========== Min-Max normalization: all mapped to [0,1], 1 = best ==========
# For "lower is better":  norm = (Vmax - Vi) / (Vmax - Vmin)
# For "higher is better": norm = (Vi - Vmin) / (Vmax - Vmin)
raw = {m: [models[m][k] for k in metric_keys] for m in models}
all_vals = np.array(list(raw.values()))  # shape: (7, 5)

normalized = {}
for m in models:
    norm = []
    for j in range(len(metric_keys)):
        col = all_vals[:, j]
        vmin, vmax = col.min(), col.max()
        if vmax == vmin:
            norm.append(1.0)
        elif lower_is_better[j]:
            norm.append((vmax - raw[m][j]) / (vmax - vmin))
        else:
            norm.append((raw[m][j] - vmin) / (vmax - vmin))
    normalized[m] = norm

# ========== Colors ==========
colors = {
    'LSTM+GRU': '#E53935',   # red
    'CNN+LSTM': '#FB8C00',   # orange
    'CNN+GRU':  '#43A047',   # green
    'CatBoost': '#1E88E5',   # blue
    'XGBoost':  '#8E24AA',   # purple
    'LightGBM': '#00ACC1',   # cyan
    'GBDT':     '#6D4C41',   # brown
}

# ========== Plot ==========
N = len(metrics)
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles += angles[:1]

fig, ax = plt.subplots(figsize=(9, 8), subplot_kw=dict(polar=True))
fig.patch.set_facecolor('white')
ax.set_facecolor('#FAFAFA')
ax.spines['polar'].set_visible(False)

# Grid circles
for level in [0.2, 0.4, 0.6, 0.8, 1.0]:
    circle = np.full(N + 1, level)
    ax.plot(angles, circle, color='#CCCCCC', linewidth=0.5, linestyle='-', alpha=0.6)

# Plot each model
for model_name in dl_models + tree_models:
    values = normalized[model_name] + [normalized[model_name][0]]

    is_dl = model_name in dl_models
    linestyle = '-' if is_dl else '--'
    linewidth = 2.5 if is_dl else 2.0
    marker = 'o' if is_dl else 's'

    ax.plot(angles, values,
            color=colors[model_name],
            linewidth=linewidth,
            linestyle=linestyle,
            label=model_name,
            marker=marker,
            markersize=6,
            markerfacecolor=colors[model_name],
            markeredgecolor='white',
            markeredgewidth=1.0,
            alpha=0.85,
            zorder=3)

    ax.fill(angles, values,
            color=colors[model_name],
            alpha=0.04)

# Axis labels
ax.set_xticks(angles[:-1])
ax.set_xticklabels(metrics, fontsize=14, fontweight='bold')

# Radial ticks
ax.set_ylim(0, 1.08)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=9, color='#666666')
ax.tick_params(axis='y', pad=8)
ax.tick_params(axis='x', pad=18)

# ========== Legend ==========
from matplotlib.lines import Line2D

legend_elements = []
legend_elements.append(Line2D([0], [0], color='none', label='Hybrid Deep Learning:'))
for m in dl_models:
    legend_elements.append(Line2D([0], [0], color=colors[m], linewidth=2.5,
                                   linestyle='-', marker='o', markersize=6,
                                   markerfacecolor=colors[m], markeredgecolor='white',
                                   label=f'  {m}'))
legend_elements.append(Line2D([0], [0], color='none', label=''))
legend_elements.append(Line2D([0], [0], color='none', label='Gradient Boosting Tree:'))
for m in tree_models:
    legend_elements.append(Line2D([0], [0], color=colors[m], linewidth=2.0,
                                   linestyle='--', marker='s', markersize=6,
                                   markerfacecolor=colors[m], markeredgecolor='white',
                                   label=f'  {m}'))

ax.legend(handles=legend_elements,
          loc='upper left',
          bbox_to_anchor=(1.12, 1.08),
          fontsize=11,
          frameon=True,
          fancybox=True,
          shadow=False,
          edgecolor='#CCCCCC',
          facecolor='white',
          borderpad=1.0,
          labelspacing=0.6)

# Title
ax.set_title('Model Performance Comparison ',
             fontsize=16, fontweight='bold', pad=30, color='#333333')

# Note
fig.text(0.5, 0.02,
         'Note: All metrics are min-max normalized (1 = best performance among all models)',
         ha='center', fontsize=10, color='#888888', style='italic')

plt.tight_layout()
plt.savefig(r'c:\Users\Jason\Desktop\codes\wenxianzongshu\tupian\radar_chart_1min.png',
            dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.savefig(r'c:\Users\Jason\Desktop\codes\wenxianzongshu\tupian\radar_chart_1min.pdf',
            bbox_inches='tight', facecolor='white', edgecolor='none')
print("[OK] Radar chart saved:")
print("   PNG: tupian/radar_chart_1min.png")
print("   PDF: tupian/radar_chart_1min.pdf")
plt.close()
