# -*- coding: utf-8 -*-
"""LSTM Memory Cell - v5 详细版，更接近参考图"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib
matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['mathtext.fontset'] = 'stix'

fig, ax = plt.subplots(1, 1, figsize=(14, 13))
fig.patch.set_facecolor('white')
ax.set_facecolor('white')
ax.set_xlim(-1.5, 14)
ax.set_ylim(-1.5, 12.5)
ax.set_aspect('equal')
ax.axis('off')

C_FG='#AB47BC'; C_IG='#00ACC1'; C_OG='#FB8C00'
C_ND='#E91E63'; C_ADD='#43A047'; C_LN='#444'
R = 0.35

def circ(x,y,fc,ec,txt='',fs=13,tc='white'):
    ax.add_patch(plt.Circle((x,y),R,fc=fc,ec=ec,lw=2,zorder=5))
    if txt: ax.text(x,y,txt,ha='center',va='center',fontsize=fs,fontweight='bold',color=tc,zorder=6)

def harr(x1,x2,y,c=C_LN,lw=1.5):
    ax.annotate('',xy=(x2,y),xytext=(x1,y),arrowprops=dict(arrowstyle='->',color=c,lw=lw,mutation_scale=16),zorder=3)

def varr(x,y1,y2,c=C_LN,lw=1.5):
    ax.annotate('',xy=(x,y2),xytext=(x,y1),arrowprops=dict(arrowstyle='->',color=c,lw=lw,mutation_scale=16),zorder=3)

def hln(x1,x2,y,c=C_LN,lw=1.5): ax.plot([x1,x2],[y,y],color=c,lw=lw,zorder=2)
def vln(x,y1,y2,c=C_LN,lw=1.5): ax.plot([x,x],[y1,y2],color=c,lw=lw,zorder=2)

def dbox(x,y,w,h,ec,label='',lx=None,ly=None):
    for fa,ea,al in [(ec,ec,0.08),('none',ec,1.0)]:
        ax.add_patch(mpatches.FancyBboxPatch((x,y),w,h,
            boxstyle="round,pad=0.08,rounding_size=0.2",
            facecolor=fa,edgecolor=ea,linewidth=2.2,linestyle='--',alpha=al,zorder=1))
    if label:
        ax.text(lx if lx else x+w/2, ly if ly else y+h-0.3, label,
                ha='center',va='top',fontsize=14,fontweight='bold',color=ec,fontstyle='italic',zorder=6)

# ===== 大框: LSTM Cell =====
dbox(-0.8, -0.5, 13.5, 12.2, C_ND, 'LSTM Cell', lx=6.5, ly=0.0)

# ===== 三个门子框 (等大 w=4.2, h=3.2) =====
GW, GH = 4.2, 3.2
dbox(1.8, 8.0, GW, GH, C_IG, 'Input Gate', ly=11.0)
dbox(8.0, 8.0, GW, GH, C_OG, 'Output Gate', ly=11.0)
dbox(3.5, 1.0, GW, GH, C_FG, 'Forget Gate', ly=1.3)

# ===== 核心节点坐标 =====
# Input Gate 内部
ct_x, ct_y = 3.9, 9.5   # C̃_t (tanh candidate)
# Output Gate 内部
ot_x, ot_y = 10.1, 9.5  # o_t (σ)
# Forget Gate 内部
ft_x, ft_y = 5.6, 2.5   # f_t (σ)

# 中间计算层 (y=6.0 主线)
it_x, it_y = 1.5, 6.0    # i_t (σ) - 左侧
mul1_x, mul1_y = 3.9, 6.0  # × (i_t × C̃_t)
add_x, add_y = 6.5, 6.0    # + (cell update)
mul2_x, mul2_y = 6.5, 4.5  # × (f_t × C_{t-1})
tanh2_x, tanh2_y = 9.0, 6.0 # tanh(C_t)
mul3_x, mul3_y = 10.1, 6.0   # × (o_t × tanh)

# ===== 绘制所有节点 =====
# i_t
circ(it_x, it_y, C_IG, '#00838F', r'$i_t$')
ax.text(it_x, it_y-0.6, r'$\sigma$', ha='center', fontsize=13, color=C_IG, fontweight='bold')

# C̃_t
circ(ct_x, ct_y, C_IG, '#00838F', r'$\tilde{C}_t$', fs=12)
ax.text(ct_x, ct_y-0.6, 'tanh', ha='center', fontsize=12, color=C_IG, fontweight='bold')

# ×1 (i_t × C̃_t)
circ(mul1_x, mul1_y, C_ND, '#C2185B', '×', fs=15)

# + (add)
circ(add_x, add_y, C_ADD, '#2E7D32', '+', fs=16)

# ×2 (f_t × C_{t-1})
circ(mul2_x, mul2_y, C_ND, '#C2185B', '×', fs=15)

# f_t
circ(ft_x, ft_y, C_FG, '#7B1FA2', r'$f_t$')
ax.text(ft_x, ft_y-0.6, r'$\sigma$', ha='center', fontsize=13, color=C_FG, fontweight='bold')

# o_t
circ(ot_x, ot_y, C_OG, '#E65100', r'$o_t$')
ax.text(ot_x, ot_y-0.6, r'$\sigma$', ha='center', fontsize=13, color=C_OG, fontweight='bold')

# tanh(C_t)
circ(tanh2_x, tanh2_y, C_ND, '#C2185B', r'$C_t$', fs=12)
ax.text(tanh2_x, tanh2_y-0.6, 'tanh', ha='center', fontsize=12, color=C_ND, fontweight='bold')

# ×3 (o_t × tanh)
circ(mul3_x, mul3_y, C_ND, '#C2185B', '×', fs=15)

# ===== 内部正交连接 =====
# i_t → ×1 (水平右)
harr(it_x+R, mul1_x-R, it_y, c=C_IG)

# C̃_t → ×1 (垂直下)
varr(ct_x, ct_y-R, mul1_y+R, c=C_IG)

# ×1 → + (水平右)
harr(mul1_x+R, add_x-R, mul1_y, c=C_LN)

# f_t → ×2 (垂直上)
varr(ft_x, ft_y+R, mul2_y-R, c=C_FG)
# 但 f_t 在 x=5.6, ×2 在 x=6.5, 需要折线
# f_t 上 → 水平右 → ×2
vln(ft_x, ft_y+R, mul2_y, c=C_FG)
hln(ft_x, mul2_x, mul2_y, c=C_FG)
# 用箭头到 ×2
# 实际上直接用折线: f_t向上到y=4.5，再水平到×2
# 已经画了 vln 和 hln，再画箭头尖
ax.plot([mul2_x-0.05], [mul2_y], '<', color=C_FG, ms=6, zorder=4)

# ×2 → + (垂直上)
varr(mul2_x, mul2_y+R, add_y-R, c=C_LN)

# C_{t-1} 进入 → ×2 (从左水平)
ax.text(-1.2, mul2_y, r'$C_{t-1}$', fontsize=14, fontweight='bold', color='#333', ha='center', va='center')
harr(-0.5, mul2_x-R, mul2_y, c='#333', lw=2)

# + → tanh(C_t) (水平右)
harr(add_x+R, tanh2_x-R, add_y, c='#333', lw=2)

# tanh(C_t) → ×3 (水平右)
harr(tanh2_x+R, mul3_x-R, tanh2_y, c='#333')

# o_t → ×3 (垂直下)
varr(ot_x, ot_y-R, mul3_y+R, c=C_OG)

# ×3 → h_t (水平右)
harr(mul3_x+R, 13.0, mul3_y, c='#333', lw=2)
ax.text(13.3, mul3_y, r'$h_t$', fontsize=14, fontweight='bold', color='#333', ha='left', va='center')

# ===== 四组输入 =====

# --- Input Gate 输入 (从顶部进入 C̃_t) ---
ax.text(3.0, 12.2, r'$x_t$', fontsize=13, fontweight='bold', color='#333', ha='center')
ax.text(4.8, 12.2, r'$h_{t-1}$', fontsize=13, fontweight='bold', color='#888', ha='center')
varr(3.0, 11.9, ct_y+R+0.6, c=C_IG)
varr(4.8, 11.9, ct_y+R+0.6, c=C_IG)
# 折线汇合到 C̃_t
hln(3.0, ct_x, ct_y+R+0.6, c=C_IG)
hln(4.8, ct_x, ct_y+R+0.6, c=C_IG)
varr(ct_x, ct_y+R+0.6, ct_y+R, c=C_IG)
ax.text(2.5, 10.8, r'$W_c$', fontsize=12, color=C_IG, ha='center')
ax.text(5.3, 10.8, r'$W_{cs}$', fontsize=12, color=C_IG, ha='center')

# --- Output Gate 输入 (从顶部进入 o_t) ---
ax.text(9.2, 12.2, r'$x_t$', fontsize=13, fontweight='bold', color='#333', ha='center')
ax.text(11.0, 12.2, r'$h_{t-1}$', fontsize=13, fontweight='bold', color='#888', ha='center')
varr(9.2, 11.9, ot_y+R+0.6, c=C_OG)
varr(11.0, 11.9, ot_y+R+0.6, c=C_OG)
hln(9.2, ot_x, ot_y+R+0.6, c=C_OG)
hln(11.0, ot_x, ot_y+R+0.6, c=C_OG)
varr(ot_x, ot_y+R+0.6, ot_y+R, c=C_OG)
ax.text(8.7, 10.8, r'$W_o$', fontsize=12, color=C_OG, ha='center')
ax.text(11.5, 10.8, r'$W_{os}$', fontsize=12, color=C_OG, ha='center')

# --- i_t 输入 (从左侧进入) ---
ax.text(-1.2, 7.2, r'$x_t$', fontsize=13, fontweight='bold', color='#333', ha='center')
ax.text(-1.2, 4.8, r'$h_{t-1}$', fontsize=13, fontweight='bold', color='#888', ha='center')
harr(-0.8, it_x-R-0.3, 7.2, c=C_IG)
harr(-0.8, it_x-R-0.3, 4.8, c=C_IG)
# 折线汇合到 i_t
vln(it_x-R-0.3, 4.8, 7.2, c=C_IG)
harr(it_x-R-0.3, it_x-R, it_y, c=C_IG)
ax.text(-0.5, 7.6, r'$W_i$', fontsize=12, color=C_IG, ha='center')
ax.text(-0.5, 4.4, r'$W_{is}$', fontsize=12, color=C_IG, ha='center')

# --- Forget Gate 输入 (从底部进入 f_t) ---
ax.text(4.7, -1.2, r'$x_t$', fontsize=13, fontweight='bold', color='#333', ha='center')
ax.text(6.5, -1.2, r'$h_{t-1}$', fontsize=13, fontweight='bold', color='#888', ha='center')
varr(4.7, -0.8, ft_y-R-0.6, c=C_FG)
varr(6.5, -0.8, ft_y-R-0.6, c=C_FG)
hln(4.7, ft_x, ft_y-R-0.6, c=C_FG)
hln(6.5, ft_x, ft_y-R-0.6, c=C_FG)
varr(ft_x, ft_y-R-0.6, ft_y-R, c=C_FG)
ax.text(4.2, 0.5, r'$W_f$', fontsize=12, color=C_FG, ha='center')
ax.text(7.0, 0.5, r'$W_{fs}$', fontsize=12, color=C_FG, ha='center')

# ===== C_t 输出标签 =====
# 从 + 向上分支一条线标注 C_t
vln(add_x, add_y+R, 7.5, c='#333', lw=1.2)
ax.text(add_x+0.3, 7.5, r'$C_t$', fontsize=12, color='#333', ha='left')

# ===== 图题 =====
ax.text(6.5, -1.3, 'Architecture of a LSTM memory cell',
        ha='center', fontsize=15, color='#333', fontstyle='italic')

plt.tight_layout(pad=0.3)
out = r'c:\Users\Jason\Desktop\codes\wenxianzongshu\tupian\lstm_architecture.png'
plt.savefig(out, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.savefig(out.replace('.png','.pdf'), bbox_inches='tight', facecolor='white', edgecolor='none')
print(f'[OK] Saved: {out}')
plt.close()
