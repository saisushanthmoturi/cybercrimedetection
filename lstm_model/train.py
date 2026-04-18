"""
LSTM Cybercrime Detection — UNSW-NB15  [IMPROVED v3]
======================================================
Improvements over v2:
  ① SMOTE oversampling on minority attack classes (Worms, Analysis, Backdoor etc.)
  ② Larger BiLSTM (256→128 units) + Bahdanau Self-Attention layer
  ③ Focal Loss for binary head (α=0.75, γ=2) — focuses on hard/misclassified samples
  ④ Label Smoothing (ε=0.05) on multi-class head for better calibration
  ⑤ Cosine LR decay with warm restarts (CosineDecayRestarts)
  ⑥ Youden-J optimal threshold (maximises Sensitivity + Specificity)
  ⑦ Per-epoch Recall + Precision metrics tracked alongside AUC
"""

import os, json, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, f1_score, accuracy_score, precision_score, recall_score,
)
from imblearn.over_sampling import SMOTE

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, LSTM, Bidirectional, Dense, Dropout, BatchNormalization,
    Layer, Multiply, Softmax, GlobalAveragePooling1D, Reshape,
    Permute, Flatten, Lambda
)
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, CSVLogger
)
from tensorflow.keras.optimizers.schedules import CosineDecayRestarts
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
import tensorflow.keras.backend as K
import joblib

warnings.filterwarnings('ignore')

# ─── CONFIG ──────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE_DIR, '..', 'archive (3)')
TRAIN_CSV = os.path.join(DATA_DIR, 'UNSW_NB15_training-set.csv')
TEST_CSV  = os.path.join(DATA_DIR, 'UNSW_NB15_testing-set.csv')
OUT_DIR   = os.path.join(BASE_DIR, 'outputs')
MDL_DIR   = os.path.join(BASE_DIR, 'models')
LOG_DIR   = os.path.join(BASE_DIR, 'logs')
for d in [OUT_DIR, MDL_DIR, LOG_DIR]: os.makedirs(d, exist_ok=True)

SEED           = 42
BATCH_SIZE     = 256          # smaller batch → more gradient updates
EPOCHS         = 80
LSTM_U         = [256, 128]   # ← bigger than before (was 128/64)
DROPOUT        = 0.3
SEQ_LEN        = 1
FOCAL_ALPHA    = 0.75         # weight on positive (attack) class in focal loss
FOCAL_GAMMA    = 2.0          # focus on hard examples
LABEL_SMOOTH   = 0.05         # multi-class label smoothing
SMOTE_THRESH   = 3000         # upsample any class with fewer samples to this count

tf.random.set_seed(SEED); np.random.seed(SEED)

print("=" * 70)
print("  BiLSTM+Attention Cybercrime Detector — Improved v3")
print("=" * 70)
print(f"  TF {tf.__version__}  |  LSTM={LSTM_U}  |  FocalLoss α={FOCAL_ALPHA} γ={FOCAL_GAMMA}")
print()

# ─── 1. LOAD ─────────────────────────────────────────────────────────────────
print("[1/8]  Loading data …")
train_df = pd.read_csv(TRAIN_CSV)
test_df  = pd.read_csv(TEST_CSV)
print(f"       Train {train_df.shape}  |  Test {test_df.shape}")

# ─── 2. PREPROCESS ───────────────────────────────────────────────────────────
print("[2/8]  Preprocessing …")
CAT_COLS  = ['proto', 'service', 'state']
DROP_COLS = ['id', 'attack_cat', 'label']

le_dict = {}
for col in CAT_COLS:
    le = LabelEncoder()
    le.fit(pd.concat([train_df[col], test_df[col]]).astype(str))
    train_df[col] = le.transform(train_df[col].astype(str))
    test_df[col]  = le.transform(test_df[col].astype(str))
    le_dict[col]  = le

le_cat = LabelEncoder()
le_cat.fit(pd.concat([train_df['attack_cat'], test_df['attack_cat']]).astype(str))
train_df['attack_cat_enc'] = le_cat.transform(train_df['attack_cat'].astype(str))
test_df['attack_cat_enc']  = le_cat.transform(test_df['attack_cat'].astype(str))
CLASS_NAMES = le_cat.classes_.tolist()
NUM_CLASSES = len(CLASS_NAMES)
print(f"       Classes ({NUM_CLASSES}): {CLASS_NAMES}")

FEATURE_COLS = [c for c in train_df.columns if c not in DROP_COLS + ['attack_cat_enc']]
X_tr_raw = train_df[FEATURE_COLS].values.astype(np.float32)
X_te_raw = test_df[FEATURE_COLS].values.astype(np.float32)
y_train_bin = train_df['label'].values
y_test_bin  = test_df['label'].values
y_train_mc  = train_df['attack_cat_enc'].values
y_test_mc   = test_df['attack_cat_enc'].values

scaler = StandardScaler()
X_tr_sc = np.clip(scaler.fit_transform(X_tr_raw), -10, 10)
X_te_sc = np.clip(scaler.transform(X_te_raw),      -10, 10)
X_test_3d = X_te_sc.reshape(-1, SEQ_LEN, X_te_sc.shape[1])

# ─── 3. SMOTE — upsample rare attack categories ───────────────────────────────
print("[3/8]  Applying SMOTE to rare attack categories …")
print("       Class distribution before SMOTE:")
uniq, cnts = np.unique(y_train_mc, return_counts=True)
for u, c in zip(uniq, cnts):
    print(f"         {CLASS_NAMES[u]:20s}: {c:5d} {'⚠️ rare' if c < SMOTE_THRESH else ''}")

# Build desired sampling strategy: bring small classes up to SMOTE_THRESH
strat = {}
for u, c in zip(uniq, cnts):
    if c < SMOTE_THRESH:
        strat[u] = SMOTE_THRESH

if strat:
    sm = SMOTE(sampling_strategy=strat, random_state=SEED, k_neighbors=3)
    X_sm, y_mc_sm = sm.fit_resample(X_tr_sc, y_train_mc)
    # Regenerate binary labels from mc labels (Normal class = 6 in our encoder)
    NORMAL_IDX = CLASS_NAMES.index('Normal')
    y_bin_sm = (y_mc_sm != NORMAL_IDX).astype(int)
    print(f"       After SMOTE: {X_tr_sc.shape[0]} → {X_sm.shape[0]} samples")
else:
    X_sm, y_bin_sm, y_mc_sm = X_tr_sc, y_train_bin, y_train_mc
    print("       No rare classes detected — SMOTE skipped")

print("       Class distribution after SMOTE:")
uniq2, cnts2 = np.unique(y_mc_sm, return_counts=True)
for u, c in zip(uniq2, cnts2):
    print(f"         {CLASS_NAMES[u]:20s}: {c:5d}")

# ─── 4. TRAIN/VAL SPLIT ─────────────────────────────────────────────────────
y_mc_oh = to_categorical(y_mc_sm, NUM_CLASSES)
# Apply label smoothing manually
y_mc_smooth = y_mc_oh * (1 - LABEL_SMOOTH) + LABEL_SMOOTH / NUM_CLASSES

X_tr, X_val, y_tr_b, y_val_b, y_tr_mc, y_val_mc = train_test_split(
    X_sm, y_bin_sm, y_mc_smooth,
    test_size=0.15, random_state=SEED, stratify=y_bin_sm)

X_tr_3d  = X_tr.reshape(-1, SEQ_LEN, X_tr.shape[1])
X_val_3d = X_val.reshape(-1, SEQ_LEN, X_val.shape[1])
X_train_3d_full = X_sm.reshape(-1, SEQ_LEN, X_sm.shape[1])   # for evaluation
print(f"\n       Train/Val split → {X_tr_3d.shape[0]} / {X_val_3d.shape[0]}")

# ─── 5. LOSSES ───────────────────────────────────────────────────────────────
print("[4/8]  Defining custom losses …")

def focal_loss_fn(y_true, y_pred):
    """Focal Loss for binary output — focuses on hard/misclassified examples."""
    epsilon = tf.keras.backend.epsilon()
    y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)
    p_t    = tf.where(tf.equal(y_true, 1), y_pred, 1 - y_pred)
    alpha_t= tf.where(tf.equal(y_true, 1),
                      tf.constant(FOCAL_ALPHA, dtype=tf.float32),
                      tf.constant(1 - FOCAL_ALPHA, dtype=tf.float32))
    bce    = -tf.math.log(p_t)
    focal  = alpha_t * tf.pow(1.0 - p_t, FOCAL_GAMMA) * bce
    return tf.reduce_mean(focal)

# ─── 6. MODEL with Self-Attention ────────────────────────────────────────────
print("[5/8]  Building BiLSTM + Attention model …")
n_feat = X_tr_3d.shape[2]

# Bahdanau-style soft attention over time steps
class SelfAttention(Layer):
    def __init__(self, units=64, **kwargs):
        super().__init__(**kwargs)
        self.W = Dense(units, activation='tanh')
        self.V = Dense(1)

    def call(self, x):
        score  = self.V(self.W(x))                    # (batch, T, 1)
        weight = tf.nn.softmax(score, axis=1)          # (batch, T, 1)
        ctx    = tf.reduce_sum(weight * x, axis=1)     # (batch, hidden)
        return ctx

inp = Input(shape=(SEQ_LEN, n_feat), name='input')

# BiLSTM block 1
x = Bidirectional(LSTM(LSTM_U[0], return_sequences=True,
                        recurrent_dropout=0.0), name='bilstm1')(inp)
x = BatchNormalization()(x)
x = Dropout(DROPOUT)(x)

# BiLSTM block 2
x = Bidirectional(LSTM(LSTM_U[1], return_sequences=True,
                        recurrent_dropout=0.0), name='bilstm2')(x)
x = BatchNormalization()(x)
x = Dropout(DROPOUT)(x)

# Self-Attention → weighted context vector
ctx = SelfAttention(units=128, name='attention')(x)

# Shared representation
shared = Dense(128, activation='relu', name='shared_dense')(ctx)
shared = BatchNormalization()(shared)
shared = Dropout(0.25)(shared)

# ── Binary head ──
b = Dense(64, activation='relu')(shared)
b = Dropout(0.2)(b)
b_out = Dense(1, activation='sigmoid', name='binary_output')(b)

# ── Multi-class head ──
m = Dense(128, activation='relu')(shared)
m = Dropout(0.2)(m)
m_out = Dense(NUM_CLASSES, activation='softmax', name='multiclass_output')(m)

model = Model(inp, [b_out, m_out], name='BiLSTM_Attn_v3')

# Cosine LR with warm restarts  (first restart at step 2000)
lr_schedule = CosineDecayRestarts(
    initial_learning_rate=5e-4,
    first_decay_steps=2000,
    t_mul=2.0, m_mul=0.9, alpha=1e-6
)

model.compile(
    optimizer=Adam(learning_rate=lr_schedule, clipnorm=1.0),
    loss={'binary_output': focal_loss_fn,
          'multiclass_output': 'categorical_crossentropy'},
    loss_weights={'binary_output': 1.0, 'multiclass_output': 0.6},
    metrics={
        'binary_output':     [
            'accuracy',
            tf.keras.metrics.AUC(name='auc'),
            tf.keras.metrics.Recall(name='recall'),
            tf.keras.metrics.Precision(name='precision'),
        ],
        'multiclass_output': ['accuracy'],
    }
)
model.summary()
total_params = model.count_params()
print(f"\n       Total parameters: {total_params:,}")

# ─── 7. TRAIN ────────────────────────────────────────────────────────────────
print("[6/8]  Training …")
cbs = [
    EarlyStopping(monitor='val_binary_output_auc', mode='max',
                  patience=12, restore_best_weights=True, verbose=1),
    ModelCheckpoint(os.path.join(MDL_DIR, 'lstm_best.keras'),
                    monitor='val_binary_output_auc', mode='max',
                    save_best_only=True, verbose=1),
    CSVLogger(os.path.join(LOG_DIR, 'training_log.csv'), append=False),
]
t0 = time.time()
history = model.fit(
    X_tr_3d,
    {'binary_output': y_tr_b, 'multiclass_output': y_tr_mc},
    validation_data=(X_val_3d, {'binary_output': y_val_b, 'multiclass_output': y_val_mc}),
    epochs=EPOCHS, batch_size=BATCH_SIZE,
    callbacks=cbs, verbose=1,
)
train_time = time.time() - t0
epochs_done = len(history.history['loss'])
print(f"\n       Done — {train_time:.1f}s ({epochs_done} epochs)")

# ─── 8. THRESHOLD TUNING (Youden-J) ─────────────────────────────────────────
print("[7/8]  Finding optimal threshold with Youden-J …")
val_prob_bin, _ = model.predict(X_val_3d, batch_size=1024, verbose=0)
val_prob_bin    = val_prob_bin.ravel()

# Youden J = Sensitivity + Specificity - 1  (best operating point on ROC)
fpr_v, tpr_v, thresh_v = roc_curve(y_val_b, val_prob_bin)
j_scores  = tpr_v - fpr_v               # Youden J statistic
best_idx  = np.argmax(j_scores)
THRESHOLD = float(np.clip(thresh_v[best_idx], 0.1, 0.9))
THRESHOLD = round(THRESHOLD, 3)

# Also compute F1 at this threshold to report
val_preds = (val_prob_bin >= THRESHOLD).astype(int)
val_f1    = f1_score(y_val_b, val_preds)
val_rec   = recall_score(y_val_b, val_preds)
print(f"       Youden threshold = {THRESHOLD}  |  Val F1 = {val_f1:.4f}  |  Val Recall = {val_rec:.4f}")

# ─── 9. FULL EVALUATION ─────────────────────────────────────────────────────
print("[8/8]  Full evaluation …")

CYAN='#38bdf8'; RED='#f87171'; GREEN='#34d399'; AMBER='#fbbf24'

def evaluate(X, y_bin, y_mc, label):
    p_bin, p_mc = model.predict(X, batch_size=1024, verbose=0)
    pred_bin = (p_bin.ravel() >= THRESHOLD).astype(int)
    pred_mc  = np.argmax(p_mc, axis=1)

    acc  = accuracy_score(y_bin, pred_bin)
    prec = precision_score(y_bin, pred_bin, zero_division=0)
    rec  = recall_score(y_bin, pred_bin, zero_division=0)
    f1   = f1_score(y_bin, pred_bin, zero_division=0)
    auc  = roc_auc_score(y_bin, p_bin.ravel())
    cm   = confusion_matrix(y_bin, pred_bin)
    fn   = int(cm[1][0]);  fp = int(cm[0][1])

    mc_acc = accuracy_score(y_mc, pred_mc)
    mc_f1  = f1_score(y_mc, pred_mc, average='weighted', zero_division=0)
    mc_cm  = confusion_matrix(y_mc, pred_mc, labels=list(range(NUM_CLASSES)))
    rep    = classification_report(y_mc, pred_mc, target_names=CLASS_NAMES, zero_division=0)

    print(f"\n  ╔══════════════════════════════════════════════════════╗")
    print(f"  ║  {label:<52}║")
    print(f"  ╠══════════════════════════════════════════════════════╣")
    print(f"  ║  Accuracy   : {acc*100:7.3f}%                              ║")
    print(f"  ║  Precision  : {prec*100:7.3f}%                              ║")
    print(f"  ║  Recall     : {rec*100:7.3f}%  ← attack detection rate     ║")
    print(f"  ║  F1-Score   : {f1*100:7.3f}%                              ║")
    print(f"  ║  ROC-AUC    : {auc*100:7.3f}%                              ║")
    print(f"  ╠══════════════════════════════════════════════════════╣")
    print(f"  ║  ✅ True Attacks  : {cm[1][1]:>7,}                        ║")
    print(f"  ║  ❌ Missed (FN)  : {fn:>7,}                        ║")
    print(f"  ║  ⚠️  False Alarm  : {fp:>7,}                        ║")
    print(f"  ║  ✅ True Normal   : {cm[0][0]:>7,}                        ║")
    print(f"  ╠══════════════════════════════════════════════════════╣")
    print(f"  ║  Multi-class Acc : {mc_acc*100:6.2f}%                        ║")
    print(f"  ║  Multi-class F1  : {mc_f1*100:6.2f}%  (weighted)             ║")
    print(f"  ╚══════════════════════════════════════════════════════╝")
    print(f"\n{rep}")

    return dict(acc=acc,prec=prec,rec=rec,f1=f1,auc=auc,fn=fn,fp=fp,
                cm_bin=cm,mc_acc=mc_acc,mc_f1=mc_f1,cm_mc=mc_cm,
                bin_prob=p_bin.ravel(), mc_prob=p_mc)

# Note: evaluate on ORIGINAL (non-SMOTE) train set for honest reporting
X_orig_train = X_tr_sc.reshape(-1, SEQ_LEN, X_tr_sc.shape[1])
train_m = evaluate(X_orig_train, y_train_bin, y_train_mc, "TRAIN SET (original, no SMOTE)")
test_m  = evaluate(X_test_3d,   y_test_bin,  y_test_mc,  "TEST SET")

print(f"\n  ▸ IMPROVEMENT SUMMARY")
print(f"    AUC gap     : {(train_m['auc']-test_m['auc'])*100:+.2f}%  {'✅ OK' if abs(train_m['auc']-test_m['auc'])<0.02 else '⚠️'}")
print(f"    Train Recall: {train_m['rec']*100:.2f}%")
print(f"    Test Recall : {test_m['rec']*100:.2f}%")
print(f"    Test FN     : {test_m['fn']:,}  ({test_m['fn']/y_test_bin.sum()*100:.2f}% missed)")
print(f"    Test MC Acc : {test_m['mc_acc']*100:.2f}%")

# ─── PLOTS ───────────────────────────────────────────────────────────────────
hist = history.history
ep   = range(1, epochs_done + 1)

# 1. Training curves
fig, axs = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('BiLSTM+Attention (Improved v3) — Training History', fontsize=14, fontweight='bold')

pairs = [
    (axs[0,0], 'binary_output_accuracy',  'val_binary_output_accuracy',  'Accuracy', CYAN, RED),
    (axs[0,1], 'binary_output_auc',       'val_binary_output_auc',       'ROC-AUC',  CYAN, RED),
    (axs[0,2], 'binary_output_recall',    'val_binary_output_recall',    'Recall',   GREEN, AMBER),
    (axs[1,0], 'loss',                    'val_loss',                    'Total Loss',CYAN, RED),
    (axs[1,1], 'binary_output_precision', 'val_binary_output_precision', 'Precision',CYAN, RED),
    (axs[1,2], 'multiclass_output_accuracy','val_multiclass_output_accuracy','MC Acc',GREEN,AMBER),
]
for ax, tr_key, va_key, title, c1, c2 in pairs:
    if tr_key in hist:
        ax.plot(ep, hist[tr_key], color=c1, lw=2, label='Train')
    if va_key in hist:
        ax.plot(ep, hist[va_key], color=c2, lw=2, ls='--', label='Val')
    if 'Recall' in title:
        ax.axhline(0.95, color='gray', ls=':', lw=1.5, label='Target 95%')
    ax.set_title(title, fontweight='bold'); ax.legend(fontsize=9); ax.grid(alpha=.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '1_training_curves.png'), dpi=150, bbox_inches='tight')
plt.close()

# 2. Binary CM
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle(f'Binary Confusion Matrix (Threshold={THRESHOLD})', fontsize=13, fontweight='bold')
for ax, cm, title, cmap in zip(axes,
        [train_m['cm_bin'], test_m['cm_bin']],
        ['TRAINING SET', 'TEST SET'], ['Blues', 'Oranges']):
    norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
    ann  = np.array([[f"{v:,}\n({p:.1f}%)" for v,p in zip(r,rn)] for r,rn in zip(cm, norm)])
    sns.heatmap(cm, annot=ann, fmt='', cmap=cmap, ax=ax,
                xticklabels=['Normal','Attack'], yticklabels=['Normal','Attack'],
                linewidths=.5, annot_kws={"size":11})
    ax.set_title(title, fontweight='bold', fontsize=12)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '2_binary_confusion_train_vs_test.png'), dpi=150, bbox_inches='tight')
plt.close()

# 3. Multi-class CM
fig, axes = plt.subplots(1, 2, figsize=(22, 9))
fig.suptitle('Multi-class Confusion Matrix — Train vs Test', fontsize=13, fontweight='bold')
for ax, cm, title, cmap in zip(axes,
        [train_m['cm_mc'], test_m['cm_mc']],
        ['TRAINING SET', 'TEST SET'], ['Blues', 'Greens']):
    norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9) * 100
    sns.heatmap(norm, annot=cm, fmt='d', cmap=cmap, ax=ax,
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                linewidths=.5, annot_kws={"size":7}, vmin=0, vmax=100)
    ax.set_title(title, fontweight='bold', fontsize=12)
    plt.setp(ax.get_xticklabels(), rotation=40, ha='right', fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '3_multiclass_confusion_train_vs_test.png'), dpi=150, bbox_inches='tight')
plt.close()

# 4. ROC
fpr_tr, tpr_tr, _ = roc_curve(y_train_bin, train_m['bin_prob'])
fpr_te, tpr_te, _ = roc_curve(y_test_bin,  test_m['bin_prob'])
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(fpr_tr, tpr_tr, color=CYAN, lw=2.5, label=f'Train AUC={train_m["auc"]:.4f}')
ax.plot(fpr_te, tpr_te, color=RED,  lw=2.5, ls='--', label=f'Test  AUC={test_m["auc"]:.4f}')
ax.plot([0,1],[0,1],'k--',lw=1,alpha=.4)
ax.axvline(test_m['fp']/(test_m['fp']+train_m['cm_bin'][0][0]+1e-9), color='white', ls=':', lw=1, alpha=.5)
ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
ax.set_title('ROC Curve — Train vs Test', fontweight='bold')
ax.legend(); ax.grid(alpha=.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '4_roc_train_vs_test.png'), dpi=150, bbox_inches='tight')
plt.close()

# 5. Per-class recall bar
per_class_rec = []
for i in range(NUM_CLASSES):
    row = test_m['cm_mc'][i]
    tot = row.sum()
    per_class_rec.append(row[i] / tot if tot > 0 else 0)

fig, ax = plt.subplots(figsize=(12, 5))
cols = [GREEN if r > 0.7 else AMBER if r > 0.4 else RED for r in per_class_rec]
bars = ax.bar(CLASS_NAMES, [r*100 for r in per_class_rec], color=cols, edgecolor='none', zorder=3)
ax.axhline(70, color='white', ls='--', lw=1, alpha=.3, label='70% target')
for bar, r in zip(bars, per_class_rec):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
            f'{r*100:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
ax.set_ylabel('Recall (%)'); ax.set_ylim(0, 115)
ax.set_title('Per-Class Recall — Test Set (Improved v3)', fontweight='bold')
ax.legend(); ax.grid(alpha=.2, axis='y')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '5_per_class_recall.png'), dpi=150, bbox_inches='tight')
plt.close()

# 6. Metric comparison bar
fig, ax = plt.subplots(figsize=(10, 6))
labels = ['Accuracy','Precision','Recall','F1','AUC']
tr_v = [train_m['acc'], train_m['prec'], train_m['rec'], train_m['f1'], train_m['auc']]
te_v = [test_m['acc'],  test_m['prec'],  test_m['rec'],  test_m['f1'],  test_m['auc']]
x = np.arange(len(labels)); w = .35
b1 = ax.bar(x-w/2, [v*100 for v in tr_v], w, label='Train', color=CYAN+'88', edgecolor=CYAN, lw=2, zorder=3)
b2 = ax.bar(x+w/2, [v*100 for v in te_v], w, label='Test',  color=RED+'88',  edgecolor=RED,  lw=2, zorder=3)
for bar in list(b1)+list(b2):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+.3,
            f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylim(70, 107); ax.set_ylabel('Score (%)')
ax.set_title(f'Train vs Test — BiLSTM+Attention (Threshold={THRESHOLD})', fontweight='bold')
ax.legend(); ax.grid(alpha=.3, axis='y')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '5_metric_comparison.png'), dpi=150, bbox_inches='tight')
plt.close()

# ─── SAVE ARTIFACTS ──────────────────────────────────────────────────────────
joblib.dump(scaler,       os.path.join(MDL_DIR, 'scaler.pkl'))
joblib.dump(le_dict,      os.path.join(MDL_DIR, 'le_dict.pkl'))
joblib.dump(le_cat,       os.path.join(MDL_DIR, 'le_cat.pkl'))
joblib.dump(FEATURE_COLS, os.path.join(MDL_DIR, 'feature_cols.pkl'))
model.save(os.path.join(MDL_DIR, 'lstm_final.keras'))

# Threshold sweep for dashboard
thresh_sweep = []
for t in np.arange(0.05, 0.95, 0.02):
    p = (val_prob_bin >= t).astype(int)
    thresh_sweep.append({
        't':    round(float(t), 2),
        'rec':  round(float(recall_score(y_val_b, p, zero_division=0)), 4),
        'prec': round(float(precision_score(y_val_b, p, zero_division=0)), 4),
        'f1':   round(float(f1_score(y_val_b, p, zero_division=0)), 4),
    })

metrics_out = {
    "model_name":         "BiLSTM+Attention v3 (SMOTE + Focal Loss)",
    "dataset":            "UNSW-NB15",
    "improvements":       ["SMOTE minority oversampling", "Self-Attention layer",
                           "Focal Loss (α=0.75 γ=2)", "Label Smoothing (ε=0.05)",
                           "Cosine LR Restarts", "Youden-J threshold"],
    "decision_threshold":  THRESHOLD,
    "focal_alpha":         FOCAL_ALPHA,
    "focal_gamma":         FOCAL_GAMMA,
    "smote_threshold":     SMOTE_THRESH,
    "class_names":         CLASS_NAMES,
    "total_params":        int(total_params),
    "epochs_trained":      epochs_done,
    "training_time_sec":   round(train_time, 1),
    "train": {
        "binary":    {"accuracy": round(float(train_m['acc']),4),
                      "precision":round(float(train_m['prec']),4),
                      "recall":   round(float(train_m['rec']),4),
                      "f1":       round(float(train_m['f1']),4),
                      "auc":      round(float(train_m['auc']),4),
                      "false_negatives": int(train_m['fn']),
                      "false_positives": int(train_m['fp'])},
        "multiclass":{"accuracy": round(float(train_m['mc_acc']),4),
                      "f1_weighted": round(float(train_m['mc_f1']),4)},
        "confusion_matrix_binary":      train_m['cm_bin'].tolist(),
        "confusion_matrix_multiclass":  train_m['cm_mc'].tolist(),
    },
    "test": {
        "binary":    {"accuracy": round(float(test_m['acc']),4),
                      "precision":round(float(test_m['prec']),4),
                      "recall":   round(float(test_m['rec']),4),
                      "f1":       round(float(test_m['f1']),4),
                      "auc":      round(float(test_m['auc']),4),
                      "false_negatives": int(test_m['fn']),
                      "false_positives": int(test_m['fp'])},
        "multiclass":{"accuracy": round(float(test_m['mc_acc']),4),
                      "f1_weighted": round(float(test_m['mc_f1']),4)},
        "confusion_matrix_binary":      test_m['cm_bin'].tolist(),
        "confusion_matrix_multiclass":  test_m['cm_mc'].tolist(),
    },
    "history": {k: [round(float(v), 5) for v in vals]
                for k, vals in hist.items()},
    "roc_train": {"fpr": [round(float(v),5) for v in fpr_tr[::max(1,len(fpr_tr)//500)].tolist()],
                  "tpr": [round(float(v),5) for v in tpr_tr[::max(1,len(tpr_tr)//500)].tolist()]},
    "roc_test":  {"fpr": [round(float(v),5) for v in fpr_te[::max(1,len(fpr_te)//500)].tolist()],
                  "tpr": [round(float(v),5) for v in tpr_te[::max(1,len(tpr_te)//500)].tolist()]},
    "per_class_recall_test":   [round(float(r), 4) for r in per_class_rec],
    "threshold_sweep":         thresh_sweep,
}
with open(os.path.join(OUT_DIR, 'metrics.json'), 'w') as f:
    json.dump(metrics_out, f, indent=2)

# ─── FINAL SUMMARY ───────────────────────────────────────────────────────────
print()
print("=" * 70)
print("  ✅  IMPROVED MODEL v3 — FINAL RESULTS")
print("=" * 70)
print(f"  Threshold (Youden-J): {THRESHOLD}")
print(f"  Architecture       : BiLSTM({LSTM_U[0]},{LSTM_U[1]}) + Self-Attention")
print(f"  Loss               : Focal (α={FOCAL_ALPHA}, γ={FOCAL_GAMMA})")
print()
print(f"  {'Metric':<22}  {'TRAIN':>10}  {'TEST':>10}")
print(f"  {'-'*50}")
for nm, tr, te in [
    ("Accuracy",        train_m['acc'],  test_m['acc']),
    ("Precision",       train_m['prec'], test_m['prec']),
    ("Recall ↑",        train_m['rec'],  test_m['rec']),
    ("F1-Score",        train_m['f1'],   test_m['f1']),
    ("ROC-AUC",         train_m['auc'],  test_m['auc']),
    ("MC Accuracy",     train_m['mc_acc'],test_m['mc_acc']),
]:
    print(f"  {nm:<22}  {tr*100:>9.3f}%  {te*100:>9.3f}%")
print()
print(f"  Test FN (Missed attacks) : {test_m['fn']:,}")
print(f"  Test FP (False alarms)   : {test_m['fp']:,}")
print(f"  metrics.json saved → {OUT_DIR}")
print("=" * 70)
