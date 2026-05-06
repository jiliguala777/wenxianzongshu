"""
Multi-scale trend charts: 5 separate figures (one per metric)
Each figure shows 7 models across 5 time intervals.
- Hybrid Deep Learning: solid lines + circle markers
- Gradient Boosting Tree: dashed lines + square markers
Saved to tupian/fig2/
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['mathtext.fontset'] = 'stix'

# Output directory
out_dir = r'c:\Users\Jason\Desktop\codes\wenxianzongshu\tupian\fig2'
os.makedirs(out_dir, exist_ok=True)

# ========== All data from result.log ==========
intervals = ['60min\n(1,440)', '30min\n(2,877)', '10min\n(8,604)', '5min\n(17,195)', '1min\n(85,836)']
x = np.arange(len(intervals))

# R2
r2 = {
    'LSTM+GRU':  [0.642999, 0.658664, 0.878356, 0.948955, 0.992865],
    'CNN+LSTM':  [0.496150, 0.612580, 0.923284, 0.939405, 0.977564],
    'CNN+GRU':   [0.418643, 0.509606, 0.873032, 0.903398, 0.983518],
    'CatBoost':  [0.747065, 0.823416, 0.860101, 0.893983, 0.988608],
    'XGBoost':   [0.740186, 0.823036, 0.842461, 0.885255, 0.989567],
    'LightGBM':  [0.735587, 0.820147, 0.852767, 0.883917, 0.991440],
    'GBDT':      [0.700680, 0.801134, 0.827483, 0.871121, 0.972821],
}

# MAE
mae = {
    'LSTM+GRU':  [0.522932, 0.508660, 0.337386, 0.227835, 0.083643],
    'CNN+LSTM':  [0.611947, 0.534786, 0.269452, 0.247393, 0.162527],
    'CNN+GRU':   [0.746083, 0.657999, 0.343116, 0.264909, 0.131057],
    'CatBoost':  [0.465267, 0.360436, 0.353450, 0.315942, 0.101491],
    'XGBoost':   [0.484992, 0.377403, 0.372743, 0.326563, 0.098853],
    'LightGBM':  [0.489525, 0.376462, 0.363922, 0.327999, 0.088992],
    'GBDT':      [0.520453, 0.394553, 0.387294, 0.344981, 0.174981],
}

# RMSE
rmse = {
    'LSTM+GRU':  [0.773627, 0.682038, 0.444131, 0.288258, 0.107640],
    'CNN+LSTM':  [0.919068, 0.726623, 0.352704, 0.314069, 0.190873],
    'CNN+GRU':   [0.987230, 0.817505, 0.453747, 0.371556, 0.163597],
    'CatBoost':  [0.651181, 0.490562, 0.476292, 0.415425, 0.136010],
    'XGBoost':   [0.659976, 0.491089, 0.505429, 0.432187, 0.130158],
    'LightGBM':  [0.665791, 0.495081, 0.488617, 0.434700, 0.117902],
    'GBDT':      [0.708378, 0.520593, 0.528911, 0.458033, 0.198033],
}

# MAPE
mape = {
    'LSTM+GRU':  [24.984694, 15.603995, 11.388807, 6.526596, 2.864383],
    'CNN+LSTM':  [31.423208, 16.961434,  9.275062, 8.065940, 5.912845],
    'CNN+GRU':   [29.685080, 19.619633, 13.335586, 9.806390, 4.693242],
    'CatBoost':  [21.493472, 12.111486, 13.829720, 10.785620, 3.435042],
    'XGBoost':   [21.743802, 12.164396, 14.816343, 11.000879, 3.429125],
    'LightGBM':  [21.838195, 12.165149, 13.888797, 11.016700, 2.965077],
    'GBDT':      [24.017246, 13.048949, 16.259512, 12.347065, 6.347065],
}

# CVRMSE
cvrmse = {
    'LSTM+GRU':  [19.372501, 17.108618, 11.131958,  7.233255,  2.694638],
    'CNN+LSTM':  [23.014525, 18.226996,  8.840376,  7.880921,  4.778301],
    'CNN+GRU':   [24.721372, 20.506729, 11.372982,  9.832728,  4.095456],
    'CatBoost':  [16.306318, 12.305519, 11.938055, 10.424256,  3.404845],
    'XGBoost':   [16.526559, 12.318733, 12.668363, 10.844860,  3.258356],
    'LightGBM':  [16.672176, 12.418876, 12.246990, 10.907910,  2.951532],
    'GBDT':      [17.738604, 13.058842, 13.256938, 11.493404,  5.493404],
}

# Model groups
dl_models = ['LSTM+GRU', 'CNN+LSTM', 'CNN+GRU']
tree_models = ['CatBoost', 'XGBoost', 'LightGBM', 'GBDT']

# Colors
colors = {
    'LSTM+GRU': '#E53935',
    'CNN+LSTM': '#FB8C00',
    'CNN+GRU':  '#43A047',
    'CatBoost': '#1E88E5',
    'XGBoost':  '#8E24AA',
    'LightGBM': '#00ACC1',
    'GBDT':     '#6D4C41',
}

# ========== 5 metrics to plot ==========
all_metrics = [
    (r2,     'R²',        'R2',     True),
    (mae,    'MAE',       'MAE',    False),
    (rmse,   'RMSE',      'RMSE',   False),
    (mape,   'MAPE (%)',  'MAPE',   False),
    (cvrmse, 'CVRMSE (%)', 'CVRMSE', False),
]

from matplotlib.lines import Line2D

for data, ylabel, fname, higher_better in all_metrics:

    fig, ax = plt.subplots(figsize=(10, 6.5))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('#FAFAFA')

    # Plot each model
    for model_name in dl_models + tree_models:
        is_dl = model_name in dl_models
        linestyle = '-' if is_dl else '--'
        linewidth = 2.5 if is_dl else 2.0
        marker = 'o' if is_dl else 's'
        markersize = 8 if is_dl else 7

        ax.plot(x, data[model_name],
                color=colors[model_name],
                linewidth=linewidth,
                linestyle=linestyle,
                marker=marker,
                markersize=markersize,
                markerfacecolor=colors[model_name],
                markeredgecolor='white',
                markeredgewidth=1.5,
                label=model_name,
                alpha=0.9,
                zorder=3)

        # (value labels removed to keep chart clean)

    # Crossover highlight
    ax.axvspan(1.5, 2.5, alpha=0.06, color='#FF5722', zorder=0)
    ax.axvline(x=2, color='#CCCCCC', linewidth=1, linestyle=':', alpha=0.8, zorder=1)

    # Formatting
    ax.set_xticks(x)
    ax.set_xticklabels(intervals, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=15, fontweight='bold')
    ax.set_xlabel('Data Collection Interval (Sample Size)', fontsize=13, fontweight='bold',
                  color='#555555', labelpad=10)
    ax.set_title(f'{ylabel} across Different Time Intervals',
                 fontsize=16, fontweight='bold', color='#333333', pad=15)
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    ax.tick_params(axis='both', labelsize=11)

    # ========== Legend ==========
    legend_elements = []
    legend_elements.append(Line2D([0], [0], color='none', label='Hybrid Deep Learning:'))
    for m in dl_models:
        legend_elements.append(Line2D([0], [0], color=colors[m], linewidth=2.5,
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
              loc='best',
              fontsize=10,
              frameon=True,
              fancybox=True,
              shadow=False,
              edgecolor='#CCCCCC',
              facecolor='white',
              borderpad=1.0,
              labelspacing=0.5)

    plt.tight_layout()

    # Save
    png_path = os.path.join(out_dir, f'{fname}.png')
    pdf_path = os.path.join(out_dir, f'{fname}.pdf')
    plt.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.savefig(pdf_path, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"[OK] {fname}: {png_path}")
    plt.close()

print("\n[DONE] All 5 figures saved to tupian/fig2/")
