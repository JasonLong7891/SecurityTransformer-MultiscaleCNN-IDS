"""
Prepare the TON-IoT network data used by models/hybrid_ids_ton_iot.py.

Steps:
  1. combine   the 23 Network_dataset_*.csv files into one file (22,339,021 records)
  2. split     70/30 split stratified by class (random_state = 42); in the training part, every attack class
               with more than 150,000 records is capped at 150,000 by random sampling (Normal, Ransomware and
               MITM are kept in full)
  3. test set  from the 30% partition, every record identical to a training record (all columns) is removed;
               then a fixed number of records is drawn per class (TEST_COUNTS, seed 42)
  4. chronological (optional) within each class, the earliest 70% of the records by timestamp form the
               training pool (capped as above) and the latest 30% the test pool; test records identical to a
               training record are removed and the same per-class counts are drawn

Output (in --out-dir): ton_iot_train.csv, ton_iot_test.csv, ton_iot_train_chronological.csv,
ton_iot_test_chronological.csv.

Usage:
    python data_preparation/prepare_ton_iot.py --raw-dir <folder with Network_dataset_*.csv> --out-dir data
"""
import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
CAP = 150_000
NEVER_CAPPED = ["ransomware", "mitm"]          # plus any attack class with fewer than 5,000 records
SMALL_CLASS = 5_000
TEST_COUNTS = {"backdoor": 6580, "ddos": 79722, "dos": 43896, "injection": 5904, "mitm": 316,
               "normal": 238914, "password": 22237, "ransomware": 21842, "scanning": 92183, "xss": 27323}
READ_AS_TEXT = dict(encoding="latin1", dtype=str, keep_default_na=False, na_filter=False)


def combine(raw_dir, out_file):
    files = sorted(glob.glob(str(Path(raw_dir) / "Network_dataset_*.csv")))
    if not files:
        raise SystemExit(f"no Network_dataset_*.csv files in {raw_dir}")
    frames = []
    for f in files:
        df = pd.read_csv(f, low_memory=False)
        df["source_file"] = os.path.basename(f)
        frames.append(df)
        print(f"  {os.path.basename(f)}: {len(df):,} records")
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(out_file, index=False)
    print(f"Combined {len(files)} files: {len(df):,} records -> {out_file}")


def load_combined(path):
    df = pd.concat(pd.read_csv(path, chunksize=500_000, low_memory=False, dtype={"label": "int8"}), ignore_index=True)
    df["type"] = df["type"].astype(str).str.replace("'", "").str.strip()
    print(f"Loaded {path}: {len(df):,} records")
    return df


def cap_training(train_df):
    """Normal and small attack classes are kept in full; every other attack class is capped at 150,000."""
    normal, attack = train_df[train_df["label"] == 0], train_df[train_df["label"] == 1]
    counts = attack["type"].value_counts()
    keep_all = set(NEVER_CAPPED) | set(counts[counts < SMALL_CLASS].index)
    small, large = attack[attack["type"].isin(keep_all)], attack[~attack["type"].isin(keep_all)]
    large = large.groupby("type", group_keys=False).apply(lambda g: g.sample(n=min(len(g), CAP), random_state=SEED))
    return pd.concat([normal, small, large]).sample(frac=1, random_state=SEED)


def row_keys(df):
    """Two 64-bit hashes per record (all columns, as text), used to find records identical to a training record."""
    a = pd.util.hash_pandas_object(df, index=False, hash_key="ton-clean-key-01").to_numpy(np.uint64)
    b = pd.util.hash_pandas_object(df, index=False, hash_key="ton-clean-key-02").to_numpy(np.uint64)
    return list(zip(a.tolist(), b.tolist()))


def draw_per_class(labels, keep, rng):
    picks, report = [], {}
    for c in sorted(TEST_COUNTS):
        available = np.flatnonzero((labels == c) & keep)
        n = TEST_COUNTS[c]
        pick = np.sort(rng.choice(available, size=n, replace=False)) if len(available) > n else available
        picks.append(pick)
        report[c] = {"available": int(len(available)), "selected": int(len(pick))}
    return np.sort(np.concatenate(picks)), report


def split_and_cap(df, out_dir):
    counts = df["type"].value_counts()
    single = counts[counts == 1].index.tolist()
    multi = df[~df["type"].isin(single)]
    train, test_pool = train_test_split(multi, test_size=0.3, stratify=multi["type"], random_state=SEED)
    if single:
        train = pd.concat([train, df[df["type"].isin(single)]])
    train = cap_training(train).reset_index(drop=True)
    test_pool = test_pool.reset_index(drop=True)
    train.to_csv(out_dir / "ton_iot_train.csv", index=False)
    test_pool.to_csv(out_dir / "ton_iot_test_pool.csv", index=False)
    print(f"Training set: {len(train):,} records")
    print(train["type"].value_counts().to_string())


def make_test_set(out_dir, chunksize=200_000):
    train_path, pool_path = out_dir / "ton_iot_train.csv", out_dir / "ton_iot_test_pool.csv"
    cols = pd.read_csv(train_path, nrows=0, **READ_AS_TEXT).columns.tolist()
    train_keys = set()
    for chunk in pd.read_csv(train_path, chunksize=chunksize, **READ_AS_TEXT):
        train_keys.update(row_keys(chunk[cols]))
    in_train, labels, n = [], [], 0
    for chunk in pd.read_csv(pool_path, chunksize=chunksize, **READ_AS_TEXT):
        keys = row_keys(chunk[cols])
        in_train.append(np.fromiter((k in train_keys for k in keys), dtype=bool, count=len(keys)))
        labels.append(chunk["type"].str.strip().str.strip('"').str.strip().to_numpy())
        n += len(chunk)
    in_train, labels = np.concatenate(in_train), np.concatenate(labels)
    selected, report = draw_per_class(labels, ~in_train, np.random.default_rng(SEED))
    mask = np.zeros(n, dtype=bool)
    mask[selected] = True
    out, first, offset = out_dir / "ton_iot_test.csv", True, 0
    for chunk in pd.read_csv(pool_path, chunksize=chunksize, **READ_AS_TEXT):
        m = mask[offset:offset + len(chunk)]
        offset += len(chunk)
        if m.any():
            chunk[m].to_csv(out, mode="w" if first else "a", header=first, index=False, encoding="latin1")
            first = False
    with open(out_dir / "ton_iot_test.json", "w") as f:
        json.dump({"records": int(mask.sum()), "per_class": report}, f, indent=2)
    print(f"Test set: {int(mask.sum()):,} records")


def chronological_split(df, out_dir):
    ts = pd.to_numeric(df["ts"], errors="coerce")
    df = df.loc[ts.notna()].copy()
    df["_ts"], df["_row"] = ts[ts.notna()].to_numpy(np.float64), np.arange(int(ts.notna().sum()))
    train_parts, test_parts = [], []
    for _, g in df.groupby("type", sort=True):
        g = g.sort_values(["_ts", "_row"], kind="mergesort")
        n_train = int(np.floor(0.7 * len(g)))
        train_parts.append(g.iloc[:n_train])
        test_parts.append(g.iloc[n_train:])
    train = cap_training(pd.concat(train_parts)).drop(columns=["_ts", "_row"])
    test = pd.concat(test_parts).drop(columns=["_ts", "_row"])
    train_keys = set(row_keys(train))
    keep = np.array([k not in train_keys for k in row_keys(test[train.columns])], dtype=bool)
    labels = test["type"].astype(str).str.strip().to_numpy()
    selected, report = draw_per_class(labels, keep, np.random.default_rng(SEED))
    test = test.iloc[selected]
    train.reset_index(drop=True).to_csv(out_dir / "ton_iot_train_chronological.csv", index=False)
    test.reset_index(drop=True).to_csv(out_dir / "ton_iot_test_chronological.csv", index=False)
    with open(out_dir / "ton_iot_chronological.json", "w") as f:
        json.dump({"train_records": int(len(train)), "test_records": int(len(test)), "per_class": report}, f, indent=2)
    print(f"Chronological split: {len(train):,} training and {len(test):,} test records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare the TON-IoT network data")
    parser.add_argument("--raw-dir", default="raw/ton_iot", help="folder with the 23 Network_dataset_*.csv files")
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--skip-chronological", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    combined = out_dir / "ton_iot_combined.csv"
    if not combined.exists():
        combine(args.raw_dir, combined)
    data = load_combined(combined)
    split_and_cap(data, out_dir)
    make_test_set(out_dir)
    if not args.skip_chronological:
        chronological_split(data, out_dir)
