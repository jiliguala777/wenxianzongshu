"""
Composite Performance Index (OPI) Efficiency Chart
- X-axis: Training Time (log scale)
- Y-axis: Overall Performance Index (OPI, 0-1, higher=better)
  OPI = average of 5 Min-Max normalized metrics (R², MAE, RMSE, MAPE, CVRMSE)
- Color: Model, Shape: circle=DL, square=Tree
- Each model has 5 points connected by lines (5 time scales)

ALL DATA strictly from result.log
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.lines import Line2D
matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['mathtext.fontset'] = 'stix'

out_dir = r'c:\Users\Jason\Desktop\codes\wenxianzongshu\tupian\fig3'
os.makedirs(out_dir, exist_ok=True)

# ========== ALL DATA FROM result.log ==========
# Order: [60min, 30min, 10min, 5min, 1min]
scale_labels = ['60min', '30min', '10min', '5min', '1min']
models = ['LSTM+GRU', 'CNN+LSTM', 'CNN+GRU', 'CatBoost', 'XGBoost', 'LightGBM', 'GBDT']

# Training Time (s) — from result.log Time(s) column
time_data = {
    'LSTM+GRU':  [25.0,   28.4,  117.8,  628.5,  2225.9],
    'CNN+LSTM':  [23.4,   27.8,   69.2,  176.2,   812.3],
    'CNN+GRU':   [17.0,   20.5,   55.8,  104.1,   255.4],
    'CatBoost':  [ 7.2,   11.7,   28.5,  100.2,   125.6],
    'XGBoost':   [ 3.5,    4.1,    6.1,   24.2,    59.1],
    'LightGBM':  [ 5.4,    6.2,    7.2,   14.1,    33.2],
    'GBDT':      [ 8.4,   21.1,  188.0, 1541.5,  5520.8],
}

# R² — from result.log R2 column
r2 = {
    'LSTM+GRU':  [0.642999, 0.658664, 0.878356, 0.948955, 0.992865],
    'CNN+LSTM':  [0.496150, 0.612580, 0.923284, 0.939405, 0.977564],
    'CNN+GRU':   [0.418643, 0.509606, 0.873032, 0.903398, 0.983518],
    'CatBoost':  [0.747065, 0.823416, 0.860101, 0.893983, 0.988608],
    'XGBoost':   [0.740186, 0.823036, 0.842461, 0.885255, 0.989567],
    'LightGBM':  [0.735587, 0.820147, 0.852767, 0.883917, 0.991440],
    'GBDT':      [0.700680, 0.801134, 0.827483, 0.871121, 0.972821],
}

# MAE — from result.log MAE column
mae = {
    'LSTM+GRU':  [0.522932, 0.508660, 0.337386, 0.227835, 0.083643],
    'CNN+LSTM':  [0.611947, 0.534786, 0.269452, 0.247393, 0.162527],
    'CNN+GRU':   [0.746083, 0.657999, 0.343116, 0.264909, 0.131057],
    'CatBoost':  [0.465267, 0.360436, 0.353450, 0.315942, 0.101491],
    'XGBoost':   [0.484992, 0.377403, 0.372743, 0.326563, 0.098853],
    'LightGBM':  [0.489525, 0.376462, 0.363922, 0.327999, 0.088992],
    'GBDT':      [0.520453, 0.394553, 0.387294, 0.344981, 0.174981],
}

# RMSE — from result.log RMSE column
rmse = {
    'LSTM+GRU':  [0.773627, 0.682038, 0.444131, 0.288258, 0.107640],
    'CNN+LSTM':  [0.919068, 0.726623, 0.352704, 0.314069, 0.190873],
    'CNN+GRU':   [0.987230, 0.817505, 0.453747, 0.371556, 0.163597],
    'CatBoost':  [0.651181, 0.490562, 0.476292, 0.415425, 0.136010],
    'XGBoost':   [0.659976, 0.491089, 0.505429, 0.432187, 0.130158],
    'LightGBM':  [0.665791, 0.495081, 0.488617, 0.434700, 0.117902],
    'GBDT':      [0.708378, 0.520593, 0.528911, 0.458033, 0.198033],
}

# MAPE — from result.log MAPE column
mape = {
    'LSTM+GRU':  [24.984694, 15.603995, 11.388807,  6.526596,  2.864383],
    'CNN+LSTM':  [31.423208, 16.961434,  9.275062,  8.065940,  5.912845],
    'CNN+GRU':   [29.685080, 19.619633, 13.335586,  9.806390,  4.693242],
    'CatBoost':  [21.493472, 12.111486, 13.829720, 10.785620,  3.435042],
    'XGBoost':   [21.743802, 12.164396, 14.816343, 11.000879,  3.429125],
    'LightGBM':  [21.838195, 12.165149, 13.888797, 11.016700,  2.965077],
    'GBDT':      [24.017246, 13.048949, 16.259512, 12.347065,  6.347065],
}

# CVRMSE — from result.log CVRMSE column
cvrmse = {
    'LSTM+GRU':  [19.372501, 17.108618, 11.131958,  7.233255,  2.694638],
    'CNN+LSTM':  [23.014525, 18.226996,  8.840376,  7.880921,  4.778301],
    'CNN+GRU':   [24.721372, 20.506729, 11.372982,  9.832728,  4.095456],
    'CatBoost':  [16.306318, 12.305519, 11.938055, 10.424256,  3.404845],
    'XGBoost':   [16.526559, 12.318733, 12.668363, 10.844860,  3.258356],
    'LightGBM':  [16.672176, 12.418876, 12.246990, 10.907910,  2.951532],
    'GBDT':      [17.738604, 13.058842, 13.256938, 11.493404,  5.493404],
}

# ========== Compute OPI ==========
# Collect all values for each metric (35 points = 7 models x 5 scales)
all_r2     = [v for m in models for v in r2[m]]
all_mae    = [v for m in models for v in mae[m]]
all_rmse   = [v for m in models for v in rmse[m]]
all_mape   = [v for m in models for v in mape[m]]
all_cvrmse = [v for m in models for v in cvrmse[m]]

def normalize_higher_better(val, all_vals):
    """R²: higher is better → 1 = best"""
    mn, mx = min(all_vals), max(all_vals)
    return (val - mn) / (mx - mn)

def normalize_lower_better(val, all_vals):
    """MAE/RMSE/MAPE/CVRMSE: lower is better → 1 = best"""
    mn, mx = min(all_vals), max(all_vals)
    return 1.0 - (val - mn) / (mx - mn)

# Compute OPI for each model at each scale
opi = {}
for m in models:
    opi[m] = []
    for i in range(5):
        n_r2     = normalize_higher_better(r2[m][i], all_r2)
        n_mae    = normalize_lower_better(mae[m][i], all_mae)
        n_rmse   = normalize_lower_better(rmse[m][i], all_rmse)
        n_mape   = normalize_lower_better(mape[m][i], all_mape)
        n_cvrmse = normalize_lower_better(cvrmse[m][i], all_cvrmse)
        avg = (n_r2 + n_mae + n_rmse + n_mape + n_cvrmse) / 5.0
        opi[m].append(avg)

# Print OPI for verification
print("=" * 60)
print("Overall Performance Index (OPI) — higher is better")
print("=" * 60)
for m in models:
    vals = ", ".join([f"{v:.4f}" for v in opi[m]])
    print(f"  {m:12s}: [{vals}]")
print()

# ========== Model groups & colors ==========
dl_models = ['LSTM+GRU', 'CNN+LSTM', 'CNN+GRU']
tree_models = ['CatBoost', 'XGBoost', 'LightGBM', 'GBDT']

colors = {
    'LSTM+GRU': '#E53935',
    'CNN+LSTM': '#FB8C00',
    'CNN+GRU':  '#43A047',
    'CatBoost': '#1E88E5',
    'XGBoost':  '#8E24AA',
    'LightGBM': '#00ACC1',
    'GBDT':     '#6D4C41',
}

# ========== Plot ==========
fig, ax = plt.subplots(figsize=(12, 8))
fig.patch.set_facecolor('white')
ax.set_facecolor('#FAFAFA')

for model_name in dl_models + tree_models:
    is_dl = model_name in dl_models
    t = time_data[model_name]
    o = opi[model_name]

    # Connecting line
    linestyle = '-' if is_dl else '--'
    ax.plot(t, o,
            color=colors[model_name],
            linewidth=2.0,
            linestyle=linestyle,
            alpha=0.5,
            zorder=2)

    # Markers
    marker = 'o' if is_dl else 's'
    ax.scatter(t, o,
               s=80,
               c=colors[model_name],
               marker=marker,
               alpha=0.85,
               edgecolors='white',
               linewidths=1.2,
               zorder=3)

    # Label 60min and 1min endpoints
    for i, label in enumerate(scale_labels):
        if i == 4:  # 1min
            ax.annotate(label,
                        xy=(t[i], o[i]),
                        xytext=(8, 0),
                        textcoords='offset points',
                        fontsize=7.5,
                        color=colors[model_name],
                        fontweight='bold',
                        alpha=0.75,
                        va='center')
        elif i == 0:  # 60min
            ax.annotate(label,
                        xy=(t[i], o[i]),
                        xytext=(-8, 0),
                        textcoords='offset points',
                        fontsize=7.5,
                        color=colors[model_name],
                        fontweight='bold',
                        alpha=0.75,
                        va='center',
                        ha='right')

# Log scale
ax.set_xscale('log')

# Formatting
ax.set_xlabel('Training Time (s)', fontsize=14, fontweight='bold',
              color='#444444', labelpad=10)
ax.set_ylabel('Overall Performance Index (OPI)', fontsize=14, fontweight='bold',
              color='#444444', labelpad=10)
ax.set_title('Computational Efficiency',
             fontsize=16, fontweight='bold', color='#333333', pad=15)
ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5, which='both')
ax.tick_params(axis='both', labelsize=11)
ax.set_ylim(-0.02, 1.05)
ax.set_xlim(2.5, 8000)

# Ideal zone
ax.annotate('\u2190 Ideal Zone\n(Fast + High OPI)',
            xy=(3.0, 1.03),
            fontsize=11, color='#4CAF50', fontweight='bold',
            fontstyle='italic', alpha=0.7,
            ha='left', va='top')

# OPI explanation note
ax.text(0.02, 0.02,
        'OPI = mean of Min-Max normalized R², MAE, RMSE, MAPE, CVRMSE (1 = best)',
        transform=ax.transAxes,
        fontsize=9, color='#999999', fontstyle='italic',
        ha='left', va='bottom')

# ========== Legend ==========
legend_elements = []
legend_elements.append(Line2D([0], [0], color='none', label='Hybrid Deep Learning:'))
for m in dl_models:
    legend_elements.append(Line2D([0], [0], color=colors[m], linewidth=2.0,
                                   linestyle='-', marker='o', markersize=8,
                                   markerfacecolor=colors[m], markeredgecolor='white',
                                   label=f'  {m}'))
legend_elements.append(Line2D([0], [0], color='none', label=''))
legend_elements.append(Line2D([0], [0], color='none', label='Gradient Boosting Tree:'))
for m in tree_models:
    legend_elements.append(Line2D([0], [0], color=colors[m], linewidth=2.0,
                                   linestyle='--', marker='s', markersize=7,
                                   markerfacecolor=colors[m], markeredgecolor='white',
                                   label=f'  {m}'))

ax.legend(handles=legend_elements,
          loc='lower right',
          fontsize=10,
          frameon=True,
          fancybox=True,
          edgecolor='#CCCCCC',
          facecolor='white',
          borderpad=1.0,
          labelspacing=0.5)

plt.tight_layout()

# Save
png_path = os.path.join(out_dir, 'efficiency_opi.png')
pdf_path = os.path.join(out_dir, 'efficiency_opi.pdf')
plt.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.savefig(pdf_path, bbox_inches='tight', facecolor='white', edgecolor='none')
print(f"[OK] OPI efficiency chart saved:")
print(f"   PNG: {png_path}")
print(f"   PDF: {pdf_path}")
plt.close()
