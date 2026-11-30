"""
Feature ranking used to choose the numerical fields of the CNN pathway.

Every numerical field is scored against the attack-versus-normal label with three measures:
  - random forest Gini importance (50 trees)
  - mutual information
  - absolute Pearson correlation
and the overall score is 0.4 x RF importance + 0.3 x mutual information + 0.3 x |correlation|.

Usage:
    python data_preparation/feature_ranking.py --dataset edge_iiot --csv data/DNN-EdgeIIoT-dataset.csv
    python data_preparation/feature_ranking.py --dataset ton_iot --csv data/ton_iot_combined.csv
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif

# Columns that are labels, timestamps, addresses or raw payloads, not candidate features
EXCLUDED = {
    "edge_iiot": ["attack_type", "attack_label", "frame_time", "ip_src_host", "ip_dst_host", "tcp_options",
                  "tcp_payload", "mqtt_msg", "mqtt_protoname", "mqtt_topic", "mqtt_conack_flags"],
    "ton_iot": ["type", "label", "ts", "src_ip", "dst_ip", "source_file"],
}

parser = argparse.ArgumentParser(description="RF / mutual information / correlation feature ranking")
parser.add_argument("--dataset", choices=list(EXCLUDED), required=True)
parser.add_argument("--csv", required=True)
parser.add_argument("--max-rows", type=int, default=None, help="read only the first N rows")
parser.add_argument("--out", default=None, help="output CSV (default: <dataset>_feature_ranking.csv)")
args = parser.parse_args()

# Load data and build the binary label (attack = 1, normal = 0)
df = pd.read_csv(args.csv, nrows=args.max_rows, low_memory=False)
df.columns = df.columns.str.strip().str.lower().str.replace(".", "_", regex=False).str.replace("-", "_")
if args.dataset == "edge_iiot":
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
