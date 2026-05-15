# -*- coding: utf-8 -*-
"""
研究方法论流程图 v12 - 全局字体再放大2号，边框再同步放大
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import matplotlib
matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['mathtext.fontset'] = 'stix'

fig, ax = plt.subplots(1, 1, figsize=(16, 11))
fig.patch.set_facecolor('white')
ax.set_facecolor('white')
ax.set_xlim(0, 16)
ax.set_ylim(2.2, 10.8)
ax.axis('off')

# ===== 严格网格：三列中心对齐 =====
X_L = 3.7
X_C = 8.0
X_R = 12.3

# 行间距 1.5
Y = {1: 9.7, 2: 8.1, 3: 6.5, 4: 4.9, 5: 3.3}

MW, MH = 3.2, 0.75   # 主框再放大

# ===== 每行颜色 =====
C = {
    1: ('#2C3E50', '#D5DBDB', '#1B2631', 'white',   '#2C3E50'),
    2: ('#F4D03F', '#FEF9E7', '#B7950B', '#333',    '#7D6608'),
    3: ('#27AE60', '#D5F5E3', '#1E8449', 'white',   '#1E8449'),
    4: ('#E74C3C', '#FADBD8', '#C0392B', 'white',   '#922B21'),
    5: ('#2E86C1', '#D6EAF8', '#1B4F72', 'white',   '#1B4F72'),
}

def box(x, y, w, h, text, fc, ec, fs=10, bold=False, tc='black', lw=1.5, zorder=3):
    p = FancyBboxPatch((x-w/2, y-h/2), w, h,
                        boxstyle="round,pad=0.02,rounding_size=0.05",
                        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder)
    ax.add_patch(p)
    ax.text(x, y, text, ha='center', va='center', fontsize=fs,
            fontweight='bold' if bold else 'normal', color=tc, zorder=5, linespacing=1.25)

def arr(x1, y1, x2, y2, c='#555', lw=1.6):
    ax.annotate('', xy=(x2,y2), xytext=(x1,y1),
                arrowprops=dict(arrowstyle='->', color=c, lw=lw), zorder=4)

def ln(x1, y1, x2, y2, c='#555', lw=1.5):
    ax.plot([x1,x2], [y1,y2], color=c, lw=lw, zorder=2)

# ===== 行背景色条（无缝衔接） =====
bg = {1:'#EAECEE', 2:'#FEF9E7', 3:'#E8F8F5', 4:'#FDEDEC', 5:'#EBF5FB'}
ylim_bot, ylim_top = 2.2, 10.8
rows = sorted(Y.keys())
for r in rows:
    if r == rows[0]:
        y_top = ylim_top
    else:
        y_top = (Y[r] + Y[r-1]) / 2
    if r == rows[-1]:
        y_bot = ylim_bot
    else:
        y_bot = (Y[r] + Y[r+1]) / 2
    rect = plt.Rectangle((0.2, y_bot), 15.6, y_top - y_bot,
                          fc=bg[r], ec='none', alpha=0.3, zorder=0)
    ax.add_patch(rect)

# ========== ROW 1: Data Collection ==========
fc,sfc,ec,tc,stc = C[1]
box(X_C, Y[1], MW, MH, 'Data Collection', fc=fc, ec=ec, fs=16, bold=True, tc=tc)
ax.text(X_C, Y[1]-0.50, '(Tout, Tin, RH, Heat Load — 1 min interval)',
        ha='center', fontsize=13, color='#777')
arr(X_C, Y[1]-MH/2, X_C, Y[2]+MH/2, c=ec)

# ========== ROW 2: Data Pre-processing ==========
fc,sfc,ec,tc,stc = C[2]
box(X_C, Y[2], MW, MH, 'Data Pre-processing', fc=fc, ec=ec, fs=16, bold=True, tc=tc)

# 左侧4子步骤
subs = ['Missing Value Imputation', 'Noise Smoothing',
        'Outlier Treatment', 'Data Normalization']
sh, sg = 0.30, 0.08
total_h = 4*sh + 3*sg
sy_start = Y[2] + total_h/2 - sh/2
for i, s in enumerate(subs):
    box(X_L, sy_start - i*(sh+sg), 2.9, sh, s, fc=sfc, ec=ec, fs=13, tc=stc, lw=1)
arr(X_L + 1.55, Y[2], X_C - MW/2, Y[2], c=ec)

# 右侧：重采样
box(X_R, Y[2], 2.8, 0.62, 'Multi-scale\nResampling', fc=sfc, ec=ec, fs=13, bold=True, tc=stc)
dsets = ['1 min', '5 min', '10 min', '30 min', '60 min']
for i, d in enumerate(dsets):
    box(X_R - 1.4 + i*0.70, Y[2]-0.60, 0.60, 0.26, d, fc=sfc, ec=ec, fs=11, tc=stc, lw=0.8)
arr(X_C + MW/2, Y[2], X_R - 1.4, Y[2], c=ec)

arr(X_C, Y[2]-MH/2, X_C, Y[3]+MH/2, c=ec)

# ========== ROW 3: Feature Selection ==========
fc,sfc,ec,tc,stc = C[3]
box(X_C, Y[3], MW, MH, 'Feature Selection', fc=fc, ec=ec, fs=16, bold=True, tc=tc)

# 左侧两个特征框
box(X_L, Y[3]+0.28, 2.9, 0.35, 'Environmental Factors (Tout, Tin, RH)',
    fc=sfc, ec=ec, fs=13, tc=stc, lw=1)
box(X_L, Y[3]-0.28, 2.9, 0.35, 'Temporal Features (hour, weekday)',
    fc=sfc, ec=ec, fs=13, tc=stc, lw=1)
arr(X_L + 1.55, Y[3], X_C - MW/2, Y[3], c=ec)

arr(X_C, Y[3]-MH/2, X_C, Y[4]+MH/2, c=ec)

# ========== ROW 4: Model Development ==========
fc,sfc,ec,tc,stc = C[4]
box(X_C, Y[4], MW, MH, 'Model Development', fc=fc, ec=ec, fs=16, bold=True, tc=tc)

# 左侧3子项
items = ['Hybrid Deep Learning\n(CNN-LSTM, CNN-GRU, LSTM-GRU)',
         'Gradient Boosting Trees\n(CatBoost, XGBoost, LightGBM, GBDT)',
         'Train 80% / Test 20%']
sh4, sg4 = 0.40, 0.10
total4 = 3*sh4 + 2*sg4
sy4_start = Y[4] + total4/2 - sh4/2
for i, item in enumerate(items):
    box(X_L, sy4_start - i*(sh4+sg4), 2.9, sh4, item, fc=sfc, ec=ec, fs=12, tc=stc, lw=1)
arr(X_L + 1.55, Y[4], X_C - MW/2, Y[4], c=ec)

arr(X_C, Y[4]-MH/2, X_C, Y[5]+MH/2, c=ec)

# ★ 折线箭头：Row2右(重采样) → Row4中(模型建立)
r2ec = C[2][2]
ln(X_R, Y[2]-MH/2-0.3, X_R, Y[4], c=r2ec, lw=1.5)
arr(X_R, Y[4], X_C + MW/2, Y[4], c=r2ec, lw=1.5)
ax.text(X_R + 0.18, (Y[2]+Y[4])/2, '5 datasets', ha='left', fontsize=13,
        color=r2ec, fontstyle='italic', rotation=90, va='center')

# ========== ROW 5: Model Evaluation ==========
fc,sfc,ec,tc,stc = C[5]
box(X_C, Y[5], MW, MH, 'Model Evaluation', fc=fc, ec=ec, fs=16, bold=True, tc=tc)

# 左侧5指标横排，整体中心在 X_L
metrics = ['R²', 'MAE', 'RMSE', 'MAPE', 'CVRMSE']
mw, mg = 0.7, 0.06
total_mw = 5*mw + 4*mg
start_mx = X_L - total_mw/2 + mw/2
for i, m in enumerate(metrics):
    box(start_mx + i*(mw+mg), Y[5], mw, 0.38, m, fc=sfc, ec=ec, fs=12.5, bold=True, tc=stc, lw=1)
last_mx = start_mx + 4*(mw+mg)
arr(last_mx + mw/2, Y[5], X_C - MW/2, Y[5], c=ec)

# 右侧：三项分析，中心在 X_R
analyses = ['Accuracy Analysis', 'Multi-scale Analysis', 'Efficiency Analysis']
sa, ga = 0.32, 0.08
total_a = 3*sa + 2*ga
sa_start = Y[5] + total_a/2 - sa/2
for i, a in enumerate(analyses):
    box(X_R, sa_start - i*(sa+ga), 2.7, sa, a, fc=sfc, ec=ec, fs=13, tc=stc, lw=1)
arr(X_C + MW/2, Y[5], X_R - 1.25, Y[5], c=ec)

# ================================================================
plt.tight_layout(pad=0.3)
out = r'c:\Users\Jason\Desktop\codes\wenxianzongshu\tupian\methodology_flowchart.png'
plt.savefig(out, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.savefig(out.replace('.png','.pdf'), bbox_inches='tight', facecolor='white', edgecolor='none')
print(f'[OK] Saved: {out}')
plt.close()
