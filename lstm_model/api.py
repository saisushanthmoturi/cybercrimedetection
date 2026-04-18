"""
api.py — Flask prediction API for LSTM Cybercrime Detection
============================================================
Endpoints:
  GET  /health        → model status
  POST /predict       → predict from raw feature dict
  GET  /features      → returns feature names + categories
"""

import os, json, joblib, warnings
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MDL_DIR  = os.path.join(BASE_DIR, 'models')

# ── Load artifacts ──────────────────────────────────────────────────────────
print("Loading model & preprocessors …")
import tensorflow as tf

model        = tf.keras.models.load_model(os.path.join(MDL_DIR, 'lstm_best.keras'))
scaler       = joblib.load(os.path.join(MDL_DIR, 'scaler.pkl'))
le_dict      = joblib.load(os.path.join(MDL_DIR, 'le_dict.pkl'))
le_cat       = joblib.load(os.path.join(MDL_DIR, 'le_cat.pkl'))
feature_cols = joblib.load(os.path.join(MDL_DIR, 'feature_cols.pkl'))

CAT_COLS   = ['proto', 'service', 'state']
CLASS_NAMES = le_cat.classes_.tolist()
N_FEAT      = len(feature_cols)

print(f"✅  Model loaded  |  Features: {N_FEAT}  |  Classes: {CLASS_NAMES}")

# ── Flask app ────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)   # allow cross-origin requests from the HTML dashboard

# ── Attack descriptions ──────────────────────────────────────────────────────
ATTACK_DESC = {
    "Normal":         ("✅ Normal Traffic",        "No attack detected. This appears to be legitimate network activity.", "#34d399"),
    "Generic":        ("⚠️ Generic Attack",        "A broad exploit targeting multiple system types. High volume, pattern-based.", "#f87171"),
    "Exploits":       ("🔴 Exploit Attack",         "Targeted exploitation of known vulnerabilities in software or protocols.", "#f87171"),
    "Fuzzers":        ("🟠 Fuzzer Attack",          "Sending random/invalid data to crash applications or find vulnerabilities.", "#fbbf24"),
    "DoS":            ("🔴 Denial-of-Service",      "Overwhelming the target with traffic/requests to deny service to legitimate users.", "#f87171"),
    "Reconnaissance": ("🟡 Reconnaissance",         "Network scanning and probing to gather information before a full attack.", "#fbbf24"),
    "Analysis":       ("🟠 Analysis Attack",        "Deep inspection of traffic to identify system weaknesses.", "#fbbf24"),
    "Backdoor":       ("🔴 Backdoor",               "Hidden access mechanism planted to bypass authentication and maintain persistence.", "#f87171"),
    "Shellcode":      ("🔴 Shellcode Injection",    "Machine-level code injected to exploit a buffer overflow or execution vulnerability.", "#f87171"),
    "Worms":          ("🔴 Worm",                   "Self-replicating malicious code that spreads across networks automatically.", "#f87171"),
}

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "ok",
        "model": "BiLSTM Cybercrime Detection",
        "features": N_FEAT,
        "classes": CLASS_NAMES
    })

@app.route('/features', methods=['GET'])
def features():
    return jsonify({
        "feature_names": feature_cols,
        "categorical": {
            col: le.classes_.tolist() for col, le in le_dict.items()
        }
    })

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(force=True)
        raw  = data.get('features', {})

        # Build feature vector in correct order
        vec = []
        for col in feature_cols:
            val = raw.get(col, 0)
            if col in CAT_COLS:
                # Encode categorical
                le   = le_dict[col]
                sval = str(val)
                if sval in le.classes_:
                    val = int(le.transform([sval])[0])
                else:
                    val = 0   # unknown → default
            vec.append(float(val))

        # Scale + reshape
        X = np.array(vec, dtype=np.float32).reshape(1, -1)
        X = np.clip(scaler.transform(X), -10, 10)
        X = X.reshape(1, 1, N_FEAT)   # (1, timestep=1, features)

        # Predict
        bin_prob, mc_prob = model.predict(X, verbose=0)
        bin_prob  = float(bin_prob[0][0])
        mc_probs  = mc_prob[0].tolist()
        bin_pred  = int(bin_prob >= 0.5)
        mc_pred   = int(np.argmax(mc_probs))
        mc_label  = CLASS_NAMES[mc_pred]
        mc_conf   = float(max(mc_probs))

        desc = ATTACK_DESC.get(mc_label, ("❓ Unknown", "Unrecognised pattern.", "#94a3b8"))

        return jsonify({
            "binary": {
                "label":      "Attack" if bin_pred else "Normal",
                "prediction": bin_pred,
                "confidence": round(bin_prob if bin_pred else 1 - bin_prob, 4),
                "attack_prob": round(bin_prob, 4)
            },
            "attack_category": {
                "label":      mc_label,
                "index":      mc_pred,
                "confidence": round(mc_conf, 4),
                "all_probs":  {CLASS_NAMES[i]: round(mc_probs[i], 4) for i in range(len(CLASS_NAMES))}
            },
            "display": {
                "title":       desc[0],
                "description": desc[1],
                "color":       desc[2]
            }
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    print("\n🚀  API running at http://localhost:5050")
    print("   POST /predict  |  GET /health  |  GET /features\n")
    app.run(host='0.0.0.0', port=5050, debug=False)
