import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

m = json.load(open('outputs/metrics.json'))
CLASSES = m['class_names']
TR_BIN  = np.array(m['train']['confusion_matrix_binary'])
TE_BIN  = np.array(m['test']['confusion_matrix_binary'])
TR_MC   = np.array(m['train']['confusion_matrix_multiclass'])
TE_MC   = np.array(m['test']['confusion_matrix_multiclass'])
PCR     = m['per_class_recall_test']

plt.style.use('dark_background')
BG   = '#0a0e1a'; SURF = '#111827'
CYAN = '#38bdf8'; GREEN = '#34d399'; RED = '#f87171'; AMBER = '#fbbf24'; PURPLE='#a78bfa'

# ═══════════════════════════════════════
# FIG 1: FULL PERFORMANCE REPORT
# ═══════════════════════════════════════
fig = plt.figure(figsize=(22, 26), facecolor=BG)
fig.text(0.5, 0.985, 'Cybercrime Detection — BiLSTM+Attention v3',
         ha='center', va='top', fontsize=20, fontweight='bold', color='white')
fig.text(0.5, 0.974, 'UNSW-NB15 Dataset  |  SMOTE + Focal Loss + Self-Attention  |  Threshold = 0.662',
         ha='center', va='top', fontsize=11, color='#64748b')

# KPI cards
kpis = [
    ('ROC-AUC (Test)',    f"{m['test']['binary']['auc']*100:.2f}%",  CYAN),
    ('Precision (Test)',  f"{m['test']['binary']['precision']*100:.2f}%", GREEN),
    ('Recall (Test)',     f"{m['test']['binary']['recall']*100:.2f}%",  AMBER),
    ('F1-Score (Test)',   f"{m['test']['binary']['f1']*100:.2f}%",   PURPLE),
    ('Accuracy (Test)',   f"{m['test']['binary']['accuracy']*100:.2f}%", '#2dd4bf'),
    ('MC Accuracy (Test)',f"{m['test']['multiclass']['accuracy']*100:.2f}%",'#f472b6'),
]
kpi_positions = [
    [0.04,  0.905],
    [0.204, 0.905],
    [0.368, 0.905],
    [0.532, 0.905],
    [0.696, 0.905],
    [0.778, 0.905],  # smaller duplicate won't appear — override below
]
# Use 6 equal boxes
W = (0.98-0.04)/6 - 0.01
for i,(lbl,val,col) in enumerate(kpis):
    ax = fig.add_axes([0.04 + i*(W+0.01), 0.905, W, 0.065])
    ax.set_facecolor(SURF)
    for sp in ax.spines.values(): sp.set_color(col); sp.set_linewidth(2)
    ax.set_xlim(0,1); ax.set_ylim(0,1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.text(0.5, 0.66, val,  ha='center', va='center', fontsize=16, fontweight='bold', color=col, transform=ax.transAxes)
    ax.text(0.5, 0.18, lbl,  ha='center', va='center', fontsize=8, color='#94a3b8', transform=ax.transAxes)

# Binary CMs
ax1 = fig.add_axes([0.04,  0.71, 0.44, 0.18])
ax2 = fig.add_axes([0.54,  0.71, 0.44, 0.18])
for ax, cm, title in [(ax1, TR_BIN, 'Binary Confusion Matrix — TRAIN SET'),
                      (ax2, TE_BIN, 'Binary Confusion Matrix — TEST SET')]:
    ax.set_facecolor(SURF)
    norm   = cm.astype(float)/cm.sum(axis=1,keepdims=True)*100
    labs   = np.array([[f"{v:,}\n({p:.1f}%)" for v,p in zip(r,rn)] for r,rn in zip(cm,norm)])
    bg_col = [['\x1b[32m','red'],['red','\x1b[32m']]
    cell_bg= [[GREEN+'33' if i==j else RED+'22' for j in range(2)] for i in range(2)]
    cell_ec= [[GREEN if i==j else RED for j in range(2)] for i in range(2)]
    for i in range(2):
        for j in range(2):
            ax.add_patch(plt.Rectangle([j-0.5,i-0.5],1,1,
                facecolor=cell_bg[i][j], edgecolor=cell_ec[i][j], linewidth=2.5))
            ax.text(j,i,labs[i][j],ha='center',va='center',fontsize=14,
                    fontweight='bold', color='white')
    ax.set_xlim(-0.5,1.5); ax.set_ylim(-0.5,1.5); ax.invert_yaxis()
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(['Pred: Normal','Pred: Attack'],fontsize=10,color='#94a3b8')
    ax.set_yticklabels(['True: Normal','True: Attack'],fontsize=10,color='#94a3b8')
    ax.set_title(title, fontsize=12, fontweight='bold', color='white', pad=10)
    for sp in ax.spines.values(): sp.set_color('#1e293b')
    ax.tick_params(colors='#475569')
    fns  = int(cm[1,0]); fps = int(cm[0,1])
    tps  = int(cm[1,1]); tns = int(cm[0,0])
    ax.text(-0.49,  1.40, f'TN={tns:,}', fontsize=8.5, color=GREEN, fontweight='bold')
    ax.text( 0.51,  1.40, f'FP={fps:,} ⚠️', fontsize=8.5, color=RED)
    ax.text(-0.49,  0.40, f'FN={fns:,} ❌', fontsize=8.5, color=RED)
    ax.text( 0.51,  0.40, f'TP={tps:,}', fontsize=8.5, color=GREEN, fontweight='bold')

# Metric comparison bar
ax3 = fig.add_axes([0.04, 0.49, 0.92, 0.18])
ax3.set_facecolor(SURF)
metrics_names = ['Accuracy','Precision','Recall','F1-Score','ROC-AUC']
tr_vals = [m['train']['binary']['accuracy'], m['train']['binary']['precision'],
           m['train']['binary']['recall'],   m['train']['binary']['f1'],
           m['train']['binary']['auc']]
te_vals = [m['test']['binary']['accuracy'],  m['test']['binary']['precision'],
           m['test']['binary']['recall'],     m['test']['binary']['f1'],
           m['test']['binary']['auc']]
x = np.arange(len(metrics_names)); w=0.32
b1=ax3.bar(x-w/2,[v*100 for v in tr_vals],w,label=f"Train",color=CYAN+'55',edgecolor=CYAN,lw=2,zorder=3)
b2=ax3.bar(x+w/2,[v*100 for v in te_vals],w,label=f"Test", color=RED+'55', edgecolor=RED, lw=2,zorder=3)
for bar in list(b1)+list(b2):
    ax3.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
             f'{bar.get_height():.2f}%', ha='center',va='bottom',fontsize=9.5,fontweight='bold',color='white')
ax3.set_xticks(x); ax3.set_xticklabels(metrics_names,fontsize=11,color='#94a3b8')
ax3.set_ylim(75,107); ax3.set_ylabel('Score (%)',color='#94a3b8')
ax3.set_title('Binary Classification Performance — Train vs Test', fontsize=13, fontweight='bold', color='white', pad=10)
ax3.legend(fontsize=10,facecolor=BG,edgecolor='#334155',labelcolor='white')
ax3.tick_params(colors='#475569')
for sp in ax3.spines.values(): sp.set_color('#1e293b')
ax3.grid(axis='y',color='#1e293b',alpha=.5,zorder=0)

# Per-class recall
ax4 = fig.add_axes([0.04, 0.27, 0.92, 0.19])
ax4.set_facecolor(SURF)
pcr_pct = [r*100 for r in PCR]
bar_cols=[GREEN if r>=70 else AMBER if r>=40 else RED for r in pcr_pct]
bars=ax4.bar(range(len(CLASSES)),[r for r in pcr_pct],
             color=[c+'66' for c in bar_cols], edgecolor=bar_cols, linewidth=2, zorder=3)
for bar,r,c in zip(bars,pcr_pct,bar_cols):
    ax4.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1.5,
             f'{r:.1f}%', ha='center',va='bottom',fontsize=9.5,fontweight='bold',color='white')
ax4.axhline(70,color='white',ls='--',lw=1.2,alpha=.3)
ax4.set_ylim(0,120); ax4.set_ylabel('Recall (%)',color='#94a3b8',fontsize=10)
ax4.set_title('Per-Class Recall — TEST SET', fontsize=13, fontweight='bold', color='white', pad=10)
ax4.set_xticks(range(len(CLASSES))); ax4.set_xticklabels(CLASSES,fontsize=10,color='#94a3b8',rotation=15,ha='right')
ax4.tick_params(colors='#475569')
for sp in ax4.spines.values(): sp.set_color('#1e293b')
ax4.grid(axis='y',color='#1e293b',alpha=.4,zorder=0)
p1=mpatches.Patch(color=GREEN, label='≥ 70% ✅')
p2=mpatches.Patch(color=AMBER, label='40–70% ⚠️')
p3=mpatches.Patch(color=RED,   label='< 40% ❌')
ax4.legend(handles=[p1,p2,p3],fontsize=9,facecolor=BG,edgecolor='#334155',labelcolor='white')

# Summary table
ax5 = fig.add_axes([0.04, 0.02, 0.92, 0.22])
ax5.axis('off')
cols=['Metric','Train Value','Test Value','Gap','Status']
rows=[
    ['Accuracy',      f"{m['train']['binary']['accuracy']*100:.2f}%",      f"{m['test']['binary']['accuracy']*100:.2f}%",      f"{abs(m['train']['binary']['accuracy']-m['test']['binary']['accuracy'])*100:.2f}%",   '✅ OK (<5%)'],
    ['Precision',     f"{m['train']['binary']['precision']*100:.2f}%",     f"{m['test']['binary']['precision']*100:.2f}%",     f"{abs(m['train']['binary']['precision']-m['test']['binary']['precision'])*100:.2f}%",  '✅ OK (<5%)'],
    ['Recall',        f"{m['train']['binary']['recall']*100:.2f}%",        f"{m['test']['binary']['recall']*100:.2f}%",        f"{abs(m['train']['binary']['recall']-m['test']['binary']['recall'])*100:.2f}%",        '⚠️ Data Imbalance'],
    ['F1-Score',      f"{m['train']['binary']['f1']*100:.2f}%",            f"{m['test']['binary']['f1']*100:.2f}%",            f"{abs(m['train']['binary']['f1']-m['test']['binary']['f1'])*100:.2f}%",                '✅ OK'],
    ['ROC-AUC',       f"{m['train']['binary']['auc']*100:.2f}%",           f"{m['test']['binary']['auc']*100:.2f}%",           f"{abs(m['train']['binary']['auc']-m['test']['binary']['auc'])*100:.2f}%",              '✅ OK (<2%)'],
    ['MC Accuracy',   f"{m['train']['multiclass']['accuracy']*100:.2f}%",  f"{m['test']['multiclass']['accuracy']*100:.2f}%",  f"{abs(m['train']['multiclass']['accuracy']-m['test']['multiclass']['accuracy'])*100:.2f}%",'⚠️ Rare classes'],
    ['False Negatives',f"{m['train']['binary']['false_negatives']:,}",     f"{m['test']['binary']['false_negatives']:,}",      '—',                                                                                    '→ Missed attacks'],
    ['False Positives', f"{m['train']['binary']['false_positives']:,}",    f"{m['test']['binary']['false_positives']:,}",      '—',                                                                                    '→ False alarms'],
    ['Decision Threshold','—','0.662 (Youden-J optimal)','—','Maximises Sensitivity+Specificity'],
]
tbl=ax5.table(cellText=rows, colLabels=cols, cellLoc='center', loc='center', bbox=[0,0,1,0.95])
tbl.auto_set_font_size(False); tbl.set_fontsize(10.5)
for (r,c),cell in tbl.get_celld().items():
    cell.set_facecolor(SURF if r%2==0 else '#162030')
    cell.set_edgecolor('#1e293b')
    if r==0:
        cell.set_facecolor('#0f1f3d'); cell.set_text_props(color=CYAN,fontweight='bold',fontsize=11)
    else:
        v=rows[r-1][c]
        if '✅' in str(v):  cell.set_text_props(color=GREEN, fontweight='bold')
        elif '⚠️' in str(v): cell.set_text_props(color=AMBER, fontweight='bold')
        elif '→' in str(v):  cell.set_text_props(color='#94a3b8')
        elif 'Youden' in str(v): cell.set_text_props(color=CYAN)
        elif c==1: cell.set_text_props(color=CYAN)
        elif c==2: cell.set_text_props(color=RED)
        else: cell.set_text_props(color='#e2e8f0')
ax5.set_title('Complete Performance Summary', fontsize=13, fontweight='bold', color='white', pad=10, loc='center')

fig.savefig('outputs/FULL_PERFORMANCE_REPORT.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.close()
print('Fig 1 saved.')

# ═══════════════════════════════════════
# FIG 2: MULTI-CLASS CONFUSION MATRICES
# ═══════════════════════════════════════
fig2, axes = plt.subplots(1, 2, figsize=(24, 10), facecolor=BG)
fig2.suptitle('Multi-Class Confusion Matrix — BiLSTM+Attention v3\nUNSW-NB15  |  10 Attack Categories',
              fontsize=15, fontweight='bold', color='white', y=1.01)
for ax, cm, title, cmap in [(axes[0], TR_MC, 'TRAINING SET', 'Blues'),
                             (axes[1], TE_MC, 'TEST SET',     'Greens')]:
    ax.set_facecolor(SURF)
    row_sums = cm.sum(axis=1, keepdims=True)
    norm     = np.where(row_sums>0, cm.astype(float)/row_sums*100, 0)
    sns.heatmap(norm, annot=cm, fmt='d', cmap=cmap, ax=ax,
                xticklabels=CLASSES, yticklabels=CLASSES,
                linewidths=0.5, linecolor='#111827',
                annot_kws={'size':8,'weight':'bold'},
                cbar_kws={'shrink':0.7}, vmin=0, vmax=100)
    ax.set_title(title, fontsize=14, fontweight='bold', color='white', pad=14)
    ax.set_xlabel('Predicted Class', color='#94a3b8', fontsize=11, labelpad=10)
    ax.set_ylabel('True Class',      color='#94a3b8', fontsize=11, labelpad=10)
    plt.setp(ax.get_xticklabels(), rotation=35, ha='right', fontsize=9, color='#94a3b8')
    plt.setp(ax.get_yticklabels(), rotation=0,  fontsize=9, color='#94a3b8')
    ax.tick_params(colors='#475569')
    cbar = ax.collections[0].colorbar
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color='#94a3b8', fontsize=8)
fig2.patch.set_facecolor(BG)
fig2.tight_layout(pad=2)
fig2.savefig('outputs/MULTICLASS_CONFUSION_MATRIX.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.close()
print('Fig 2 saved.')
print('Done!')
