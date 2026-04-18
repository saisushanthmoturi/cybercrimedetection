"""
save_preprocessor.py
====================
Loads training data, fits the same scaler + label encoders
used during training, and saves them to disk for the API.
Run ONCE after training.
"""
import os, sys, joblib, warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings('ignore')

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE_DIR, '..', 'archive (3)')
TRAIN_CSV = os.path.join(DATA_DIR, 'UNSW_NB15_training-set.csv')
TEST_CSV  = os.path.join(DATA_DIR, 'UNSW_NB15_testing-set.csv')
MDL_DIR   = os.path.join(BASE_DIR, 'models')

print("Loading data …")
train_df = pd.read_csv(TRAIN_CSV)
test_df  = pd.read_csv(TEST_CSV)

CAT_COLS  = ['proto', 'service', 'state']
DROP_COLS = ['id', 'attack_cat', 'label']

le_dict = {}
for col in CAT_COLS:
    le = LabelEncoder()
    combined = pd.concat([train_df[col], test_df[col]]).astype(str)
    le.fit(combined)
    train_df[col] = le.transform(train_df[col].astype(str))
    test_df[col]  = le.transform(test_df[col].astype(str))
    le_dict[col]  = le
    print(f"  {col}: {le.classes_.tolist()}")

le_cat = LabelEncoder()
le_cat.fit(pd.concat([train_df['attack_cat'], test_df['attack_cat']]).astype(str))
print(f"  attack_cat: {le_cat.classes_.tolist()}")

FEATURE_COLS = [c for c in train_df.columns if c not in DROP_COLS + ['attack_cat_enc']]
X_train_raw  = train_df[FEATURE_COLS].values.astype(np.float32)
X_test_raw   = test_df[FEATURE_COLS].values.astype(np.float32)

scaler = StandardScaler()
scaler.fit(np.vstack([X_train_raw, X_test_raw]))

# Save everything
joblib.dump(scaler,       os.path.join(MDL_DIR, 'scaler.pkl'))
joblib.dump(le_dict,      os.path.join(MDL_DIR, 'le_dict.pkl'))
joblib.dump(le_cat,       os.path.join(MDL_DIR, 'le_cat.pkl'))
joblib.dump(FEATURE_COLS, os.path.join(MDL_DIR, 'feature_cols.pkl'))

print(f"\n✅  Saved to {MDL_DIR}/")
print(f"   scaler.pkl, le_dict.pkl, le_cat.pkl, feature_cols.pkl")
print(f"   Feature count: {len(FEATURE_COLS)}")
