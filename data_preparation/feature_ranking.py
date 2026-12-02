"""
Feature ranking used to choose the numerical fields of the CNN pathway.

Every numerical field is scored against the attack-versus-normal label with three measures:
  - random forest Gini importance (50 trees)
  - mutual information
  - absolute Pearson correlation
and the overall score is 0.4 x RF importance + 0.3 x mutual information + 0.3 x |correlation|.

The ranking uses the training records only: on TON-IoT the training file written by prepare_ton_iot.py, on
Edge-IIoTset the training part of the stratified 80/20 split of the hybrid model for --seed. --all-records ranks
every record of the file instead.

Usage:
    python data_preparation/feature_ranking.py --dataset ton_iot --csv data/ton_iot_train.csv
    python data_preparation/feature_ranking.py --dataset edge_iiot --csv data/DNN-EdgeIIoT-dataset.csv --seed 42
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split

# Columns that are labels, timestamps, addresses or raw payloads, not candidate features
EXCLUDED = {
    "edge_iiot": ["attack_type", "attack_label", "frame_time", "ip_src_host", "ip_dst_host", "tcp_options",
                  "tcp_payload", "mqtt_msg", "mqtt_protoname", "mqtt_topic", "mqtt_conack_flags"],
    "ton_iot": ["type", "label", "ts", "src_ip", "dst_ip", "source_file"],
}

parser = argparse.ArgumentParser(description="RF / mutual information / correlation feature ranking")
parser.add_argument("--dataset", choices=list(EXCLUDED), required=True)
parser.add_argument("--csv", required=True)
parser.add_argument("--seed", type=int, default=42, help="Edge-IIoTset: seed of the 80/20 split")
parser.add_argument("--all-records", action="store_true", help="rank every record of the file, not only training records")
parser.add_argument("--max-rows", type=int, default=None, help="read only the first N rows (needs --all-records)")
parser.add_argument("--out", default=None, help="output CSV (default: <dataset>_feature_ranking.csv)")
args = parser.parse_args()
if args.max_rows is not None and not args.all_records:
    parser.error("--max-rows changes the training split; it can only be used with --all-records")

# Load data and build the binary label (attack = 1, normal = 0)
df = pd.read_csv(args.csv, nrows=args.max_rows, low_memory=False)
df.columns = df.columns.str.strip().str.lower().str.replace(".", "_", regex=False).str.replace("-", "_")
EDGE_CLASSES = ["Backdoor", "DDoS_HTTP", "DDoS_ICMP", "DDoS_TCP", "DDoS_UDP", "Fingerprinting", "MITM", "Normal",
                "Password", "Port_Scanning", "Ransomware", "SQL_injection", "Uploading", "Vulnerability_scanner", "XSS"]
if args.dataset == "edge_iiot":
    # same rows and the same 80/20 split as models/hybrid_ids_edge_iiot.py
    df = df[df["attack_type"].astype(str).str.strip().isin(EDGE_CLASSES)].reset_index(drop=True)
    if not args.all_records:
        df, _ = train_test_split(df, test_size=0.20, stratify=df["attack_type"].astype(str).str.strip(),
                                 random_state=args.seed)
        df = df.reset_index(drop=True)
    y = (df["attack_type"].astype(str).str.strip() != "Normal").astype(int)
else:
    y = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int)
print(f"Records: {len(df):,}   attack: {int(y.sum()):,}   normal: {int((y == 0).sum()):,}")

# Numerical candidate fields; missing values are filled with the median
features = [c for c in df.columns if c not in EXCLUDED[args.dataset] and pd.api.types.is_numeric_dtype(df[c])]
X = df[features].copy()
X = X.fillna(X.median())
print(f"Candidate numerical fields: {len(features)}")

# Three measures
rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1).fit(X, y)
mutual_info = mutual_info_classif(X, y, random_state=42)
correlation = X.corrwith(y)

ranking = pd.DataFrame({"feature": features, "rf_importance": rf.feature_importances_,
                        "mutual_info": mutual_info, "correlation": correlation.reindex(features).to_numpy()})
ranking["overall_score"] = (0.4 * ranking["rf_importance"] + 0.3 * ranking["mutual_info"] +
                            0.3 * ranking["correlation"].abs().fillna(0))
ranking = ranking.sort_values("overall_score", ascending=False).reset_index(drop=True)

out = args.out or f"{args.dataset}_feature_ranking.csv"
ranking.to_csv(out, index=False)
print(ranking.head(25).to_string(index=False))
print(f"Saved {out}")
