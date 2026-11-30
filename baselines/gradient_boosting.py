"""
Gradient-boosting baseline on the same input fields as the hybrid model, without the text pathway.

The numerical fields are used as they are, the port and flag fields as numbers, and the string fields
(protocol, service, connection state; on Edge-IIoTset also hosts, HTTP method, URI, query and MQTT fields) as
ordinal codes learned on the training data. The classifier is a histogram-based gradient boosting model
(learning rate 0.06, up to 500 iterations, depth 12, L2 1e-4, early stopping on 20% of the training data) with
class weights n / (K n_c), capped at 100.

Usage:
    python baselines/gradient_boosting.py --dataset ton_iot --seed 42
    python baselines/gradient_boosting.py --dataset edge_iiot --seed 42
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

SETTINGS = {
    "ton_iot": {
        "classes": ["Backdoor", "DDoS", "DoS", "Injection", "MITM", "Normal", "Password", "Ransomware", "Scanning",
                    "XSS"],
        "numeric": ["duration", "src_pkts", "dst_pkts", "src_bytes", "dst_bytes", "src_ip_bytes", "dst_ip_bytes",
                    "dns_qtype", "src_port", "dst_port"],
        "ordinal": ["proto", "service", "conn_state"],
    },
    "edge_iiot": {
        "classes": ["Backdoor", "DDoS_HTTP", "DDoS_ICMP", "DDoS_TCP", "DDoS_UDP", "Fingerprinting", "MITM", "Normal",
                    "Password", "Port_Scanning", "Ransomware", "SQL_injection", "Uploading", "Vulnerability_scanner",
                    "XSS"],
        "numeric": ["tcp_ack", "tcp_dstport", "tcp_srcport", "tcp_ack_raw", "tcp_seq", "udp_stream", "tcp_len",
                    "tcp_checksum", "udp_port", "mqtt_len", "icmp_seq_le", "icmp_checksum", "http_content_length",
                    "http_response", "tcp_flags", "tcp_flags_ack", "tcp_connection_rst", "tcp_connection_syn",
                    "mqtt_hdrflags"],
        "ordinal": ["ip_src_host", "ip_dst_host", "http_request_method", "http_request_full_uri",
                    "http_request_uri_query", "mqtt_protoname", "mqtt_topic"],
    },
}
TON_LABELS = {"normal": "Normal", "ddos": "DDoS", "backdoor": "Backdoor", "ransomware": "Ransomware", "dos": "DoS",
              "mitm": "MITM", "injection": "Injection", "password": "Password", "xss": "XSS", "scanning": "Scanning"}

parser = argparse.ArgumentParser(description="Gradient-boosting baseline")
parser.add_argument("--dataset", choices=list(SETTINGS), required=True)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--data-dir", default="data")
parser.add_argument("--results-dir", default="results")
args = parser.parse_args()
cfg = SETTINGS[args.dataset]

# Load data (same train/test split as the hybrid model)
if args.dataset == "ton_iot":
    frames = []
    for name in ("ton_iot_train.csv", "ton_iot_test.csv"):
        df = pd.read_csv(Path(args.data_dir) / name, encoding="latin1", low_memory=False)
        df.columns = df.columns.str.lower().str.replace("-", "_")
        df["label_name"] = df["type"].astype(str).str.replace("'", "").str.strip().str.lower().map(TON_LABELS)
        frames.append(df)
    train_df, test_df = frames
else:
    data = pd.read_csv(Path(args.data_dir) / "DNN-EdgeIIoT-dataset.csv", low_memory=False)
    data.columns = data.columns.str.strip().str.lower().str.replace(".", "_", regex=False).str.replace("-", "_")
    data["label_name"] = data["attack_type"].astype(str).str.strip()
    data = data[data["label_name"].isin(cfg["classes"])].reset_index(drop=True)
    train_df, test_df = train_test_split(data, test_size=0.20, stratify=data["label_name"], random_state=args.seed)
print(f"Training records: {len(train_df):,}   Test records: {len(test_df):,}")

# Feature matrix
def numeric(df, col):
    if col not in df.columns:
        return np.zeros(len(df))
    return pd.to_numeric(df[col].astype(str).str.replace("'", "").str.strip(), errors="coerce").fillna(0).to_numpy()

def strings(df, col):
    if col not in df.columns:
        return pd.Series([""] * len(df))
    return df[col].fillna("").astype(str).str.strip().reset_index(drop=True)

columns_train, columns_test = [], []
for col in cfg["numeric"]:
    columns_train.append(numeric(train_df, col))
    columns_test.append(numeric(test_df, col))
for col in cfg["ordinal"]:
    index = {v: i for i, v in enumerate(sorted(strings(train_df, col).unique()))}
    columns_train.append(strings(train_df, col).map(index).to_numpy(np.float64))
    columns_test.append(strings(test_df, col).map(index).fillna(-1).to_numpy(np.float64))   # unseen value -> -1
X_train, X_test = np.column_stack(columns_train), np.column_stack(columns_test)
label_index = {c: i for i, c in enumerate(cfg["classes"])}
y_train = train_df["label_name"].map(label_index).to_numpy(np.int64)
y_test = test_df["label_name"].map(label_index).to_numpy(np.int64)

# Class weights and training
counts = np.bincount(y_train, minlength=len(cfg["classes"])).astype(np.float64)
weights = np.minimum(len(y_train) / (len(cfg["classes"]) * np.maximum(counts, 1.0)), 100.0)
model = HistGradientBoostingClassifier(learning_rate=0.06, max_iter=500, max_depth=12, l2_regularization=1e-4,
                                       early_stopping=True, validation_fraction=0.2, n_iter_no_change=20,
                                       random_state=args.seed)
model.fit(X_train, y_train, sample_weight=weights[y_train])

# Evaluation
probs = np.zeros((len(y_test), len(cfg["classes"])), np.float32)
probs[:, model.classes_] = model.predict_proba(X_test)
y_pred = probs.argmax(axis=1)
labels = list(range(len(cfg["classes"])))
p, r, f, s = precision_recall_fscore_support(y_test, y_pred, labels=labels, zero_division=0)
results = {"accuracy": float(accuracy_score(y_test, y_pred)),
           "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
           "macro_f1": float(f1_score(y_test, y_pred, labels=labels, average="macro", zero_division=0)),
           "weighted_f1": float(f1_score(y_test, y_pred, labels=labels, average="weighted", zero_division=0)),
           "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                         for i, c in enumerate(cfg["classes"])}}
print(f"Test accuracy {100 * results['accuracy']:.2f}   macro-F1 {100 * results['macro_f1']:.2f}   "
      f"iterations {model.n_iter_}")

out_dir = Path(args.results_dir) / args.dataset / "gradient_boosting" / f"seed{args.seed}"
out_dir.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out_dir / "predictions.npz", y_true=y_test.astype(np.int16), y_pred=y_pred.astype(np.int16),
                    probs=probs.astype(np.float16))
with open(out_dir / "metrics.json", "w") as fh:
    json.dump({"dataset": args.dataset, "seed": args.seed, "iterations": int(model.n_iter_), "test": results}, fh,
              indent=2)
print(f"Saved predictions and metrics to {out_dir}")
