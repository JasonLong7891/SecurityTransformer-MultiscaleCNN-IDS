"""
Prepare the TON-IoT network data used by models/hybrid_ids_ton_iot.py.

Steps:
  1. combine   the 23 Network_dataset_*.csv files into one file (22,339,021 records)
  2. split     70/30 split stratified by class (random_state = 42); in the training part, every attack class
               with more than 150,000 records is capped at 150,000 by random sampling (Normal, Ransomware and
               MITM are kept in full)
  3. test set  from the 30% partition, every record identical to a training record (all columns except
               source_file) is removed;
               for the seven classes reduced by the cap (Backdoor, DDoS, DoS, Injection, Password, Scanning,
               XSS), as many records are drawn (seed 42) as the TON-IoT test file of the original submission
               holds for that class; Normal, Ransomware and MITM keep all their remaining records. The result
               (488,162 records) is checked against the expected per-class counts.
  4. chronological (optional, --original-test-file) the training records are pooled with the TON-IoT test
               file of the original submission and exact duplicates are removed; within each class, the
               earliest 70% of the records by timestamp form the training part (capped as above) and the latest
               30% the test set (expected: 562,625 records, 251 of them MITM).

Output (in --out-dir): ton_iot_train.csv, ton_iot_test.csv, ton_iot_train_chronological.csv,
ton_iot_test_chronological.csv.

Usage:
    python data_preparation/prepare_ton_iot.py --raw-dir <folder with Network_dataset_*.csv> --out-dir data \
        [--original-test-file <TON-IoT test file of the original submission, 538,917 records>]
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

# Test records per class. Capped classes: drawn to the counts of the original submission's test file.
# Normal, Ransomware and MITM: every remaining record is kept; the counts are the expected numbers.
TEST_COUNTS = {"backdoor": 6580, "ddos": 79722, "dos": 43896, "injection": 5904, "password": 22237,
               "scanning": 92183, "xss": 27323}
KEEP_ALL = {"normal": 201_719, "ransomware": 8_284, "mitm": 314}
EXPECTED_TEST_SIZE = 488_162
EXPECTED_CHRONOLOGICAL = {"test": 562_625, "mitm": 251}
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
    if len(large):
        large = pd.concat([g.sample(n=min(len(g), CAP), random_state=SEED) for _, g in large.groupby("type", sort=True)])
    return pd.concat([normal, small, large]).sample(frac=1, random_state=SEED)


def row_keys(df):
    """Two 64-bit hashes per record (the given columns, as text), used to find identical records."""
    a = pd.util.hash_pandas_object(df, index=False, hash_key="ton-clean-key-01").to_numpy(np.uint64)
    b = pd.util.hash_pandas_object(df, index=False, hash_key="ton-clean-key-02").to_numpy(np.uint64)
    return list(zip(a.tolist(), b.tolist()))


def draw_test_records(labels, keep, rng):
    """Positions of the test records: TEST_COUNTS[c] records drawn for a capped class, every available record of
    Normal, Ransomware and MITM. Raises if a class has fewer records than required or than expected."""
    picks, report = [], {}
    for c in sorted(set(TEST_COUNTS) | set(KEEP_ALL)):
        available = np.flatnonzero((labels == c) & keep)
        if c in KEEP_ALL:
            pick = available
            if len(pick) != KEEP_ALL[c]:
                raise RuntimeError(f"class {c!r}: {len(pick):,} records remain after removing training duplicates, "
                                   f"expected {KEEP_ALL[c]:,}; check the raw files and the training split")
        else:
            if len(available) < TEST_COUNTS[c]:
                raise RuntimeError(f"class {c!r}: only {len(available):,} records available, {TEST_COUNTS[c]:,} needed")
            pick = np.sort(rng.choice(available, size=TEST_COUNTS[c], replace=False))
        picks.append(pick)
        report[c] = {"available": int(len(available)), "selected": int(len(pick))}
    return np.sort(np.concatenate(picks)), report


def split_and_cap(df, out_dir):
    counts = df["type"].value_counts()
    single = counts[counts == 1].index.tolist()
    multi = df[~df["type"].isin(single)] if single else df   # no copy of the full frame when nothing is excluded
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
    # every column except source_file (the same record can occur in more than one raw file)
    cols = [c for c in pd.read_csv(train_path, nrows=0, **READ_AS_TEXT).columns if c != "source_file"]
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
    selected, report = draw_test_records(labels, ~in_train, np.random.default_rng(SEED))
    mask = np.zeros(n, dtype=bool)
    mask[selected] = True

    if int(mask.sum()) != EXPECTED_TEST_SIZE:
        raise RuntimeError(f"test set has {int(mask.sum()):,} records, expected {EXPECTED_TEST_SIZE:,}: "
                           f"{json.dumps(report, sort_keys=True)}")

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


def chronological_split(out_dir, original_test_file, chunksize=500_000):
    """Within-class chronological split of the training records pooled with the original submission's test file."""
    train = pd.read_csv(out_dir / "ton_iot_train.csv", **READ_AS_TEXT)
    original = pd.read_csv(original_test_file, **READ_AS_TEXT)
    original.columns = original.columns.str.strip()
    cols = [c for c in train.columns if c in original.columns and c != "source_file"]
    missing = sorted(set(train.columns) - set(cols) - {"source_file"})
    if missing:
        raise SystemExit(f"{original_test_file} lacks the columns {missing}")
    pool = pd.concat([train[cols], original[cols]], ignore_index=True)
    pool["type"] = pool["type"].str.replace("'", "").str.strip()
    keys = pd.Series(row_keys(pool[cols]))
    pool = pool.loc[~keys.duplicated().to_numpy()].reset_index(drop=True)
    print(f"Chronological pool: {len(train):,} training + {len(original):,} original test records -> "
          f"{len(pool):,} after removing exact duplicates")

    ts = pd.to_numeric(pool["ts"], errors="coerce")
    pool = pool.loc[ts.notna()].copy()
    pool["_ts"], pool["_row"] = ts[ts.notna()].to_numpy(np.float64), np.arange(len(pool))
    train_parts, test_parts = [], []
    for _, g in pool.groupby("type", sort=True):
        g = g.sort_values(["_ts", "_row"], kind="mergesort")
        n_train = int(np.floor(0.7 * len(g)))
        train_parts.append(g.iloc[:n_train])
        test_parts.append(g.iloc[n_train:])
    chrono_train = pd.concat(train_parts).drop(columns=["_ts", "_row"])
    chrono_train["label"] = pd.to_numeric(chrono_train["label"], errors="coerce").fillna(0).astype(int)
    chrono_train = cap_training(chrono_train)
    chrono_test = pd.concat(test_parts).drop(columns=["_ts", "_row"])

    report = {"pool_records": int(len(pool)), "train_records": int(len(chrono_train)),
              "test_records": int(len(chrono_test)),
              "test_per_class": chrono_test["type"].value_counts().sort_index().to_dict()}
    chrono_train.reset_index(drop=True).to_csv(out_dir / "ton_iot_train_chronological.csv", index=False)
    chrono_test.reset_index(drop=True).to_csv(out_dir / "ton_iot_test_chronological.csv", index=False)
    with open(out_dir / "ton_iot_chronological.json", "w") as f:
        json.dump(report, f, indent=2)
    n_mitm = int(report["test_per_class"].get("mitm", 0))
    print(f"Chronological split: {len(chrono_train):,} training and {len(chrono_test):,} test records "
          f"({n_mitm} MITM)")
    if (len(chrono_test), n_mitm) != (EXPECTED_CHRONOLOGICAL["test"], EXPECTED_CHRONOLOGICAL["mitm"]):
        print(f"WARNING: expected {EXPECTED_CHRONOLOGICAL['test']:,} test records "
              f"({EXPECTED_CHRONOLOGICAL['mitm']} MITM); check the original test file before training on this split")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare the TON-IoT network data")
    parser.add_argument("--raw-dir", default="raw/ton_iot", help="folder with the 23 Network_dataset_*.csv files")
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--original-test-file", default=None,
                        help="TON-IoT test file of the original submission (538,917 records); needed for the "
                             "chronological split, which is skipped without it")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    combined = out_dir / "ton_iot_combined.csv"
    if not combined.exists():
        combine(args.raw_dir, combined)
    data = load_combined(combined)
    split_and_cap(data, out_dir)
    make_test_set(out_dir)
    if args.original_test_file:
        chronological_split(out_dir, args.original_test_file)
    else:
        print("No --original-test-file given: chronological split skipped")
