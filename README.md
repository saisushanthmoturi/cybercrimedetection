# 🛡️ Cybercrime Detection using Machine Learning & Deep Learning

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow 2.x](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org/)
[![Status](https://img.shields.io/badge/Status-Complete-success.svg)]()

A high-performance Intrusion Detection System (IDS) developed using advanced Deep Learning architectures to detect cyberattacks in network traffic. This project implements a **BiLSTM + Self-Attention** model optimized with **Focal Loss** and **SMOTE** to handle extreme class imbalance in the UNSW-NB15 dataset.

---

## 🚀 Key Features

- **Advanced DL Architecture:** Bi-directional LSTM with Bahdanau-style Self-Attention.
- **Class Imbalance Handling:** Integrated **SMOTE** (Synthetic Minority Over-sampling Technique) to boost detection of rare attacks like Worms and Backdoors.
- **Robust Loss Function:** Utilizes **Focal Loss** ($\alpha=0.75, \gamma=2.0$) to focus training on hard-to-classify examples.
- **Interactive Dashboard:** Premium web-based dashboard for visualizing real-time metrics, confusion matrices, and model comparisons.
- **Live Inference API:** Flask-based backend allowing real-time traffic analysis through a web interface.
- **Architectural Comparison:** Comparative analysis between **LSTM** (sequential modeling) and **GNN** (structural modeling) approaches.

---

## 📊 Performance Summary (Model v3)

The model was evaluated on the **UNSW-NB15** test set (175,341 samples).

| Metric | Score |
| :--- | :--- |
| **ROC-AUC** | **98.29%** |
| **Precision** | **99.02%** |
| **F1-Score** | **90.26%** |
| **Binary Accuracy** | **87.82%** |
| **Detection Rate (Recall)** | **82.92%** |

> **Note:** Rare attack recall was significantly improved in v3 (e.g., Worms recall increased from 0% to 43.1% on the test set).

---

## 🧠 Model Architecture

The core of the system is a staged Deep Learning pipeline:

1.  **Input Layer:** 42-feature network flow vectors.
2.  **BiLSTM-1 (256 units):** Captures long-range temporal dependencies in network flow.
3.  **BiLSTM-2 (128 units):** Extracts higher-level sequential patterns.
4.  **Self-Attention Layer:** Learns to weigh specific network events based on their threat potential.
5.  **Shared Dense Heads:** Calibrated using Batch Normalization and Dropout (0.25).
6.  **Dual Output Heads:**
    *   **Binary Head:** (Attack vs. Normal) calibrated with Youden-J optimal threshold (0.662).
    *   **Multi-class Head:** (10 categories) providing specific threat classification.

---

## 📂 Project Structure

```text
.
├── dashboard/               # Frontend Visualisation
│   └── index.html           # Main Interactive Dashboard
├── lstm_model/              # Deep Learning Pipeline
│   ├── api.py               # Flask API for live inference
│   ├── train.py             # Model training & optimization script
│   ├── models/              # Serialized model artifacts (.keras, .pkl)
│   ├── outputs/             # Generated metric charts & JSON logs
│   └── logs/                # Training loss/accuracy history
├── archive (3)/             # Dataset (Excluded from Git due to size)
└── README.md                # Project Documentation
```

---

## 🛠️ Installation & Setup

### 1. Requirements
Ensure you have Python 3.9+ installed.
```bash
pip install tensorflow scikit-learn pandas numpy matplotlib seaborn flask imbalanced-learn
```

### 2. Running the Dashboard
The dashboard is a standalone premium HTML file. Simply open it in any modern browser:
```bash
# MacOS / Linux
open dashboard/index.html
```

### 3. Running Live Inference
To enable the "Live Traffic Analysis" section in the dashboard, start the Flask API:
```bash
python3 lstm_model/api.py
```
*The API runs on `localhost:5050`.*

---

## ⚖️ LSTM vs GNN Study

This project includes a comparative study between the optimized LSTM model and a Graph Neural Network (GNN) baseline:

- **LSTM Excellence:** Best for real-time packet-stream analysis and low-latency edge deployment.
- **GNN Excellence:** Superior at capturing structural host-to-host relationships and topological threat hunting (+17% higher Recall).

---

## 📜 Dataset Reference
**UNSW-NB15**: A comprehensive dataset for network intrusion detection. 
*Moustafa, Nour, and Jill Slay. "UNSW-NB15: a comprehensive data set for network intrusion detection systems (UNSW-NB15 network data set)."*

---

## 🤝 Acknowledgements
Developed as part of a Mini Project on **Cybercrime Detection using ML and DL**. Special thanks to the research community for the UNSW-NB15 dataset.
