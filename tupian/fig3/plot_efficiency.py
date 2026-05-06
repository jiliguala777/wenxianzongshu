"""
Bubble Scatter Plot: Training Time vs R² with MAE as bubble size
- X-axis: Training Time (log scale)
- Y-axis: R²
- Bubble size: MAE (larger bubble = larger error = worse)
- Color: Model
- Each model has 5 points (5 time scales) connected by lines
Saved to tupian/fig3/
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.lines import Line2D
matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['mathtext.fontset'] = 'stix'

# Output directory
out_dir = r'c:\Users\Jason\Desktop\codes\wenxianzongshu\tupian\fig3'
os.makedirs(out_dir, exist_ok=True)

# ========== Data from result.log ==========
# Order: [60min, 30min, 10min, 5min, 1min]
scale_labels = ['60min', '30min', '10min', '5min', '1min']

# Training Time (seconds)
time_data = {
    'LSTM+GRU':  [25.0,   28.4,  117.8,  628.5,  2225.9],
    'CNN+LSTM':  [23.4,   27.8,   69.2,  176.2,   812.3],
    'CNN+GRU':   [17.0,   20.5,   55.8,  104.1,   255.4],
    'CatBoost':  [ 7.2,   11.7,   28.5,  100.2,   125.6],
    'XGBoost':   [ 3.5,    4.1,    6.1,   24.2,    59.1],
    'LightGBM':  [ 5.4,    6.2,    7.2,   14.1,    33.2],
    'GBDT':      [ 8.4,   21.1,  188.0, 1541.5,  5520.8],
}

# R²
r2 = {
    'LSTM+GRU':  [0.642999, 0.658664, 0.878356, 0.948955, 0.992865],
    'CNN+LSTM':  [0.496150, 0.612580, 0.923284, 0.939405, 0.977564],
    'CNN+GRU':   [0.418643, 0.509606, 0.873032, 0.903398, 0.983518],
    'CatBoost':  [0.747065, 0.823416, 0.860101, 0.893983, 0.988608],
    'XGBoost':   [0.740186, 0.823036, 0.842461, 0.885255, 0.989567],
    'LightGBM':  [0.735587, 0.820147, 0.852767, 0.883917, 0.991440],
    'GBDT':      [0.700680, 0.801134, 0.827483, 0.871121, 0.972821],
}

# MAE (used for bubble size)
mae = {
    'LSTM+GRU':  [0.522932, 0.508660, 0.337386, 0.227835, 0.083643],
    'CNN+LSTM':  [0.611947, 0.534786, 0.269452, 0.247393, 0.162527],
    'CNN+GRU':   [0.746083, 0.657999, 0.343116, 0.264909, 0.131057],
    'CatBoost':  [0.465267, 0.360436, 0.353450, 0.315942, 0.101491],
    'XGBoost':   [0.484992, 0.377403, 0.372743, 0.326563, 0.098853],
    'LightGBM':  [0.489525, 0.376462, 0.363922, 0.327999, 0.088992],
    'GBDT':      [0.520453, 0.394553, 0.387294, 0.344981, 0.174981],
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

# ========== Bubble size scaling ==========
# Scale MAE to bubble area: min MAE -> small bubble, max MAE -> large bubble
all_mae = [v for vals in mae.values() for v in vals]
mae_min, mae_max = min(all_mae), max(all_mae)
bubble_min, bubble_max = 40, 500  # pixel area range

def mae_to_size(m):
    """Map MAE to bubble size (area in points²)"""
    norm = (m - mae_min) / (mae_max - mae_min)
    return bubble_min + norm * (bubble_max - bubble_min)

# ========== Plot ==========
fig, ax = plt.subplots(figsize=(12, 8))
fig.patch.set_facecolor('white')
ax.set_facecolor('#FAFAFA')

for model_name in dl_models + tree_models:
    is_dl = model_name in dl_models
    t = time_data[model_name]
    r = r2[model_name]
    m = mae[model_name]
    sizes = [mae_to_size(v) for v in m]

    # Draw connecting line first (behind bubbles)
    linestyle = '-' if is_dl else '--'
    ax.plot(t, r,
            color=colors[model_name],
            linewidth=1.5,
            linestyle=linestyle,
            alpha=0.4,
            zorder=2)

    # Draw bubbles
    marker = 'o' if is_dl else 's'
    ax.scatter(t, r,
               s=sizes,
               c=colors[model_name],
               marker=marker,
               alpha=0.7,
               edgecolors='white',
               linewidths=1.2,
               zorder=3,
               label=model_name)

    # Add time-scale labels next to key points (5min and 1min only to avoid clutter)
    for i, label in enumerate(scale_labels):
        if i == 4:  # 1min - label on right
            ax.annotate(label,
                        xy=(t[i], r[i]),
                        xytext=(8, 0),
                        textcoords='offset points',
                        fontsize=7.5,
                        color=colors[model_name],
                        fontweight='bold',
                        alpha=0.75,
                        va='center')
        elif i == 0:  # 60min - label on left
            ax.annotate(label,
                        xy=(t[i], r[i]),
                        xytext=(-8, 0),
                        textcoords='offset points',
                        fontsize=7.5,
                        color=colors[model_name],
                        fontweight='bold',
                        alpha=0.75,
                        va='center',
                        ha='right')

# Log scale for x-axis
ax.set_xscale('log')

# Formatting
ax.set_xlabel('Training Time (s)', fontsize=14, fontweight='bold',
              color='#444444', labelpad=10)
ax.set_ylabel('R²', fontsize=15, fontweight='bold', color='#444444', labelpad=10)
ax.set_title('Computational Efficiency',
             fontsize=16, fontweight='bold', color='#333333', pad=15)
ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5, which='both')
ax.tick_params(axis='both', labelsize=11)

# Set axis limits for better view
ax.set_ylim(0.38, 1.01)
ax.set_xlim(1, 8000)

# ========== Ideal zone annotation ==========
ax.annotate('\u2190 Ideal Zone\n(Fast + Accurate)',
            xy=(1.2, 0.99),
            fontsize=11, color='#4CAF50', fontweight='bold',
            fontstyle='italic', alpha=0.7,
            ha='left', va='top')

# ========== Legend ==========
# Model legend
legend_elements = []
legend_elements.append(Line2D([0], [0], color='none', label='Hybrid Deep Learning:'))
for m in dl_models:
    legend_elements.append(Line2D([0], [0], color=colors[m], linewidth=0,
                                   marker='o', markersize=9,
                                   markerfacecolor=colors[m], markeredgecolor='white',
                                   label=f'  {m}'))
legend_elements.append(Line2D([0], [0], color='none', label=''))
legend_elements.append(Line2D([0], [0], color='none', label='Gradient Boosting Tree:'))
for m in tree_models:
    legend_elements.append(Line2D([0], [0], color=colors[m], linewidth=0,
                                   marker='s', markersize=8,
                                   markerfacecolor=colors[m], markeredgecolor='white',
                                   label=f'  {m}'))

leg1 = ax.legend(handles=legend_elements,
                 loc='lower right',
                 fontsize=10,
                 frameon=True,
                 fancybox=True,
                 edgecolor='#CCCCCC',
                 facecolor='white',
                 borderpad=1.0,
                 labelspacing=0.5)

# Size note: circle/square size = MAE
size_note_elements = [
    Line2D([0], [0], color='none', label='Marker size represents MAE:'),
    Line2D([0], [0], color='gray', linewidth=0,
           marker='o', markersize=12, markerfacecolor='gray',
           markeredgecolor='white', alpha=0.5, label='  ● Large = High MAE'),
    Line2D([0], [0], color='gray', linewidth=0,
           marker='o', markersize=6, markerfacecolor='gray',
           markeredgecolor='white', alpha=0.5, label='  ● Small = Low MAE'),
    Line2D([0], [0], color='none', label=''),
    Line2D([0], [0], color='gray', linewidth=0,
           marker='s', markersize=12, markerfacecolor='gray',
           markeredgecolor='white', alpha=0.5, label='  ■ Large = High MAE'),
    Line2D([0], [0], color='gray', linewidth=0,
           marker='s', markersize=6, markerfacecolor='gray',
           markeredgecolor='white', alpha=0.5, label='  ■ Small = Low MAE'),
]

leg2 = ax.legend(handles=size_note_elements,
                 loc='center right',
                 fontsize=9,
                 frameon=True,
                 fancybox=True,
                 edgecolor='#CCCCCC',
                 facecolor='white',
                 borderpad=1.0,
                 labelspacing=0.6,
                 bbox_to_anchor=(1.0, 0.50))
ax.add_artist(leg1)  # Re-add first legend

plt.tight_layout()

# Save
png_path = os.path.join(out_dir, 'efficiency_bubble.png')
pdf_path = os.path.join(out_dir, 'efficiency_bubble.pdf')
plt.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.savefig(pdf_path, bbox_inches='tight', facecolor='white', edgecolor='none')
print(f"[OK] Bubble chart saved:")
print(f"   PNG: {png_path}")
print(f"   PDF: {pdf_path}")
plt.close()
