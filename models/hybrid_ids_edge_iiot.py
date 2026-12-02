"""
Hybrid intrusion detection model on Edge-IIoTset (15-class DNN file).

Each network record is processed by three pathways:
  - text pathway:        the record serialized as text, encoded by a frozen security-pretrained transformer
                         (SecureDeBERTa; DeBERTa-v3-base and SecureBERT are also supported)
  - numerical pathway:   a multiscale 1D CNN (kernel sizes 3, 5 and 7) over the scaled numerical fields
  - categorical pathway: learned embeddings of the TCP flag, connection, MQTT and HTTP-method fields
The three representations are combined by attention-gated fusion (or by concatenation / weighted averaging)
and classified into the 15 Edge-IIoTset classes. The data are split 80/20 (stratified by class) for each seed.

Place DNN-EdgeIIoT-dataset.csv in the data folder.

Examples:
    python models/hybrid_ids_edge_iiot.py --seed 42
    python models/hybrid_ids_edge_iiot.py --seed 42 --encoder debertav3 --fusion concat
    python models/hybrid_ids_edge_iiot.py --seed 42 --no-text
    python models/hybrid_ids_edge_iiot.py --seed 42 --no-host-fields
    python models/hybrid_ids_edge_iiot.py --seed 42 --quick-test       # small end-to-end check
"""
import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ======================================================================================================
# Settings
# ======================================================================================================
CLASSES = ["Backdoor", "DDoS_HTTP", "DDoS_ICMP", "DDoS_TCP", "DDoS_UDP", "Fingerprinting", "MITM", "Normal",
           "Password", "Port_Scanning", "Ransomware", "SQL_injection", "Uploading", "Vulnerability_scanner", "XSS"]
RAW_FILE = "DNN-EdgeIIoT-dataset.csv"
TEST_FRACTION = 0.20

NUMERIC_FIELDS = ["tcp_ack", "tcp_dstport", "tcp_srcport", "tcp_ack_raw", "tcp_seq", "udp_stream", "tcp_len",
                  "tcp_checksum", "udp_port", "mqtt_len", "icmp_seq_le", "icmp_checksum", "http_content_length",
                  "http_response", "has_http_request_uri_query"]
CATEGORICAL_FIELDS = ["tcp_flags", "tcp_flags_ack", "tcp_connection_rst", "tcp_connection_syn", "mqtt_hdrflags",
                      "http_request_method"]
EMBEDDING_DIMS = {"tcp_flags": 32, "tcp_flags_ack": 32, "tcp_connection_rst": 16, "tcp_connection_syn": 16,
                  "mqtt_hdrflags": 16, "http_request_method": 16}
HOST_FIELDS = ["ip_src_host", "ip_dst_host"]

# Class imbalance: the minority class MITM is raised to the size of the XSS class of the training part
MINORITY_CLASS, TARGET_CLASS = "MITM", "XSS"
SMOTE_NC_K = 2
SMOTE_NC_CONTINUOUS = {"tcp_len": "int", "mqtt_len": "int", "http_content_length": "int"}
SMOTE_NC_NOMINAL = ["tcp_ack", "tcp_dstport", "tcp_srcport", "tcp_ack_raw", "tcp_seq", "udp_stream", "tcp_checksum",
                    "udp_port", "icmp_seq_le", "icmp_checksum", "http_response", "tcp_flags", "tcp_flags_ack",
                    "tcp_connection_rst", "tcp_connection_syn", "mqtt_hdrflags", "http_request_method",
                    "ip_src_host", "ip_dst_host", "http_request_full_uri", "mqtt_topic", "mqtt_protoname",
                    "http_request_uri_query"]
MAX_CLASS_WEIGHT = 100.0

ENCODERS = {"securedeberta": {"env": "SECUREDEBERTA_PATH", "default": None, "revision": None},
            "debertav3": {"env": "DEBERTAV3_PATH", "default": "microsoft/deberta-v3-base",
                          "revision": "8ccc9b6f36199bec6961081d44eb72fb3f7353f3"},
            "securebert": {"env": "SECUREBERT_PATH", "default": "ehsanaghaei/SecureBERT",
                           "revision": "3a47918dd874e5c769efd152b51c5756a953fb67"}}
MAX_TEXT_TOKENS = 64

VALIDATION_FRACTION = 0.20
PHASES = [("warmup", 5, 2.5e-5), ("body", 8, 2.1e-5), ("finetune", 7, 6.0e-6)]   # (name, epochs, learning rate)
BATCH_SIZE = 128
L2_WEIGHT = 5e-4
LABEL_SMOOTHING = 0.1
FUSION_UNITS = 512
ATTENTION_HEADS = 4
TEXT_TABLE = "frozen_text_table"

# ======================================================================================================
# Command-line options
# ======================================================================================================
parser = argparse.ArgumentParser(description="Hybrid intrusion detection model on Edge-IIoTset")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--data-dir", default="data")
parser.add_argument("--results-dir", default="results")
parser.add_argument("--encoder", choices=list(ENCODERS), default="securedeberta")
parser.add_argument("--encoder-path", default=None, help="local folder or Hugging Face id of the text encoder")
parser.add_argument("--encoder-backend", choices=["tf", "torch"], default="tf",
                    help="framework used once to compute the frozen [CLS] vectors")
parser.add_argument("--fusion", choices=["attention", "concat", "average"], default="attention")
parser.add_argument("--no-text", action="store_true", help="remove the text pathway")
parser.add_argument("--imbalance", choices=["smotenc", "classweight", "oversample"], default="smotenc")
parser.add_argument("--no-host-fields", action="store_true",
                    help="replace the source and destination host fields by the constant 0.0.0.0")
parser.add_argument("--robustness", action="store_true", help="also evaluate test-time input perturbations")
parser.add_argument("--deterministic", action="store_true", help="deterministic TensorFlow ops (slower)")
parser.add_argument("--cache-dir", default="cache", help="cached [CLS] vectors of the frozen encoder")
parser.add_argument("--quick-test", action="store_true", help="2%% of the data and one epoch per phase")
parser.add_argument("--skip-existing", action="store_true", help="exit if this run has already been completed")
args = parser.parse_args()

run_name = ("notext" if args.no_text else args.encoder) + f"_{args.fusion}_{args.imbalance}"
if args.no_host_fields:
    run_name += "_nohosts"
if args.quick_test:
    run_name += "_quicktest"
out_dir = Path(args.results_dir) / "edge_iiot" / run_name / f"seed{args.seed}"
print(f"Run: {run_name}, seed {args.seed} -> {out_dir}")
if args.skip_existing and (out_dir / "metrics.json").exists():
    print("Already completed; skipping.")
    raise SystemExit(0)

# ======================================================================================================
# Reproducibility
# ======================================================================================================
os.environ["PYTHONHASHSEED"] = str(args.seed)
random.seed(args.seed)
np.random.seed(args.seed)

import tensorflow as tf
import keras
from keras import layers as L, ops

for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)
keras.utils.set_random_seed(args.seed)
if args.deterministic:
    tf.config.experimental.enable_op_determinism()
if tf.config.list_physical_devices("GPU"):
    keras.mixed_precision.set_global_policy("mixed_bfloat16")

# ======================================================================================================
# Load data
# ======================================================================================================
def categorical_value(series, field):
    """String value of a categorical field: the HTTP method as text, the flag fields as integer codes."""
    if field == "http_request_method":
        v = series.fillna("0").astype(str).str.strip()
        return v.where(v != "", "0")
    return pd.to_numeric(series, errors="coerce").fillna(0).astype(np.int64).astype(str)


def add_derived_fields(df):
    """One-bit indicator of an HTTP query string (computed after oversampling, from the query field itself)."""
    q = df["http_request_uri_query"].fillna("0").astype(str).str.strip()
    df["has_http_request_uri_query"] = (~q.isin(["0", "0.0", "", "nan", "NaN", "None"])).astype(np.float32)
    return df


def small_subset(df, seed, fraction=0.02, min_per_class=30):
    rng = np.random.default_rng(seed)
    keep = [rng.choice(idx, size=min(len(idx), max(min_per_class, int(np.ceil(fraction * len(idx))))), replace=False)
            for idx in df.groupby("label_name").indices.values()]
    return df.iloc[np.sort(np.concatenate(keep))].reset_index(drop=True)


data = pd.read_csv(Path(args.data_dir) / RAW_FILE, low_memory=False)
data.columns = data.columns.str.strip().str.lower().str.replace(".", "_", regex=False).str.replace("-", "_")
data["label_name"] = data["attack_type"].astype(str).str.strip()
data = data[data["label_name"].isin(CLASSES)].drop(columns=["attack_label"], errors="ignore").reset_index(drop=True)
for col in NUMERIC_FIELDS[:-1] + ["http_request_uri_query", "http_request_full_uri", "mqtt_topic", "mqtt_protoname"]:
    if col not in data.columns:
        data[col] = 0
for col in NUMERIC_FIELDS[:-1]:   # non-numeric or missing values become 0
    data[col] = pd.to_numeric(data[col].astype(str).str.replace("'", "").str.strip(),
                              errors="coerce").fillna(0).astype(np.float64)
for col in CATEGORICAL_FIELDS:
    data[col] = categorical_value(data[col], col)
for col in HOST_FIELDS:
    data[col] = "0.0.0.0" if args.no_host_fields else data[col].fillna("0.0.0.0").astype(str).str.strip()

# 80/20 train/test split, stratified by class and redrawn for every seed
train_pool, test_df = train_test_split(data, test_size=TEST_FRACTION, stratify=data["label_name"],
                                       random_state=args.seed)
train_pool, test_df = train_pool.reset_index(drop=True), test_df.reset_index(drop=True)
del data
if args.quick_test:
    train_pool, test_df = small_subset(train_pool, args.seed), small_subset(test_df, args.seed)
print(f"Training records: {len(train_pool):,}   Test records: {len(test_df):,}")

# ======================================================================================================
# Validation split: drawn from the real training records before anything is fitted or oversampled
# ======================================================================================================
train_df, val_df = train_test_split(train_pool, test_size=VALIDATION_FRACTION, stratify=train_pool["label_name"],
                                    random_state=args.seed)
train_df, val_df = train_df.reset_index(drop=True), val_df.reset_index(drop=True)
train_df["added"] = False
print(f"Training part: {len(train_df):,}   Validation part: {len(val_df):,}")

# ======================================================================================================
# Class imbalance (training part only; the validation and test records are never oversampled)
# ======================================================================================================
def smote_nc(minority, n_new, k, seed):
    """SMOTE-NC (Chawla et al., 2002) on the records of one class. Continuous fields are interpolated between a
    record and one of its k nearest neighbours; each nominal field takes its most frequent value among the k
    neighbours; every other column is copied from the base record. The synthetic records are serialized to text
    later like real records, so no token is interpolated."""
    minority = minority.reset_index(drop=True)
    m = len(minority)
    k = min(k, m - 1)
    rng = np.random.default_rng(seed)
    cont, nom = list(SMOTE_NC_CONTINUOUS), [c for c in SMOTE_NC_NOMINAL if c in minority.columns]
    raw = minority[cont].to_numpy(np.float64)
    iqr = np.percentile(raw, 75, axis=0) - np.percentile(raw, 25, axis=0)
    z = (raw - np.median(raw, axis=0)) / np.where(iqr > 0, iqr, 1.0)
    codes = np.column_stack([pd.factorize(minority[c].astype(str))[0] for c in nom])
    med_std = float(np.median(np.std(z, axis=0)))
    med_std = med_std if np.isfinite(med_std) and med_std > 0 else 1.0
    dist = ((z[:, None, :] - z[None, :, :]) ** 2).sum(axis=2)
    dist += med_std ** 2 * (codes[:, None, :] != codes[None, :, :]).sum(axis=2)
    np.fill_diagonal(dist, np.inf)
    neighbours = np.argsort(dist, axis=1, kind="stable")[:, :k]

    base = rng.integers(0, m, n_new)
    partner = neighbours[base, rng.integers(0, k, n_new)]
    lam = rng.random(n_new)
    new = minority.iloc[base].reset_index(drop=True).copy()
    for j, c in enumerate(cont):
        v = np.maximum(raw[base, j] + lam * (raw[partner, j] - raw[base, j]), 0.0)
        new[c] = np.rint(v) if SMOTE_NC_CONTINUOUS[c] == "int" else v
    for j, c in enumerate(nom):
        first_row = {}
        for r, code in enumerate(codes[:, j]):
            first_row.setdefault(code, r)
        picks = []
        for i in range(n_new):
            values, counts = np.unique(codes[neighbours[base[i]], j], return_counts=True)
            best = values[counts == counts.max()]
            picks.append(first_row[best[0] if len(best) == 1 else rng.choice(best)])
        new[c] = minority[c].iloc[picks].to_numpy()
    return new


class_counts = train_df["label_name"].value_counts()
n_minority, n_target = int(class_counts.get(MINORITY_CLASS, 0)), int(class_counts.get(TARGET_CLASS, 0))
sample_weight_by_class = None
if args.imbalance == "smotenc" and n_target > n_minority >= 2:
    synthetic = smote_nc(train_df[train_df["label_name"] == MINORITY_CLASS], n_target - n_minority, SMOTE_NC_K,
                         args.seed)
    synthetic["added"] = True
    train_df = pd.concat([train_df, synthetic], ignore_index=True)
    print(f"SMOTE-NC: {MINORITY_CLASS} {n_minority:,} -> {n_target:,} ({n_target - n_minority:,} synthetic records)")
elif args.imbalance == "oversample" and n_target > n_minority >= 1:
    extra = train_df[train_df["label_name"] == MINORITY_CLASS].sample(n=n_target - n_minority, replace=True,
                                                                     random_state=args.seed)
    extra["added"] = True
    train_df = pd.concat([train_df, extra], ignore_index=True)
    print(f"Random oversampling: {MINORITY_CLASS} {n_minority:,} -> {n_target:,}")
elif args.imbalance == "classweight":
    n_c = np.array([class_counts.get(c, 0) for c in CLASSES], dtype=np.float64)
    sample_weight_by_class = np.minimum(len(train_df) / (len(CLASSES) * np.maximum(n_c, 1.0)), MAX_CLASS_WEIGHT)
    print("Class weights:", {c: round(float(w), 3) for c, w in zip(CLASSES, sample_weight_by_class)})
train_df = train_df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
train_df, val_df, test_df = add_derived_fields(train_df), add_derived_fields(val_df), add_derived_fields(test_df)

# ======================================================================================================
# Preprocessing (fitted on the original training records only, then applied unchanged to all splits)
# ======================================================================================================
real = ~train_df["added"].to_numpy()

def signed_log(a):
    return np.sign(a) * np.log1p(np.abs(a))

scaler = StandardScaler().fit(signed_log(train_df.loc[real, NUMERIC_FIELDS].to_numpy(np.float64)))
def scale(df):
    return scaler.transform(signed_log(df[NUMERIC_FIELDS].to_numpy(np.float64))).astype(np.float32)

vocabularies = {c: sorted(train_df.loc[real, c].unique()) for c in CATEGORICAL_FIELDS}
def encode_categories(df):
    """Integer codes; a value not seen in training gets the extra index len(vocabulary)."""
    out = {}
    for c, vocab in vocabularies.items():
        index = {v: i for i, v in enumerate(vocab)}
        out[c] = df[c].map(index).fillna(len(vocab)).to_numpy(np.int32)
    return out

label_index = {c: i for i, c in enumerate(CLASSES)}
X_num = {name: scale(df) for name, df in (("train", train_df), ("val", val_df), ("test", test_df))}
X_cat = {name: encode_categories(df) for name, df in (("train", train_df), ("val", val_df), ("test", test_df))}
y = {name: df["label_name"].map(label_index).to_numpy(np.int64)
     for name, df in (("train", train_df), ("val", val_df), ("test", test_df))}

# ======================================================================================================
# Text pathway: serialize every record and encode it once with the frozen transformer
# ======================================================================================================
def serialize(df):
    """src > dst | TCP:sport->dport flags:F len:L | HTTP:content_length | URI:uri | ICMP:seq | MQTT:topic protoname | Q:query"""
    from urllib.parse import unquote

    def as_int(s):
        return pd.to_numeric(s, errors="coerce").fillna(0).astype(np.int64).astype(str)

    def as_text(s, default):
        return s.fillna(default).astype(str).str.strip().replace("", default)

    def query(v, max_chars=200):
        v = str(v).strip()
        if v in ("0", "0.0", "", "nan", "NaN", "None"):
            return "noq"
        try:
            cleaned = " ".join("".join(c if 32 <= ord(c) < 127 else " " for c in unquote(v)).split())
            return cleaned[:max_chars] if cleaned else "noq"
        except Exception:
            return "badq"

    text = (as_text(df["ip_src_host"], "0.0.0.0") + " > " + as_text(df["ip_dst_host"], "0.0.0.0") + " | " +
            "TCP:" + as_int(df["tcp_srcport"]) + "->" + as_int(df["tcp_dstport"]) +
            " flags:" + as_int(df["tcp_flags"]) + " len:" + as_int(df["tcp_len"]) + " | " +
            "HTTP:" + as_int(df["http_content_length"]) + " | " +
            "URI:" + as_text(df["http_request_full_uri"], "nouri") + " | " +
            "ICMP:" + as_int(df["icmp_seq_le"]) + " | " +
            "MQTT:" + as_text(df["mqtt_topic"], "none") + " " + as_text(df["mqtt_protoname"], "none") + " | " +
            "Q:" + df["http_request_uri_query"].fillna("0").astype(str).apply(query))
    return text.to_numpy(dtype=object)


def encode_texts(texts, encoder_path, revision):
    """[CLS] vector of each text from the frozen encoder (float16)."""
    from transformers import AutoTokenizer
    kw = {"revision": revision} if revision and not Path(encoder_path).exists() else {}
    tokenizer = AutoTokenizer.from_pretrained(encoder_path, model_max_length=MAX_TEXT_TOKENS, **kw)
    vectors, t0 = None, time.time()
    if args.encoder_backend == "torch":
        import torch
        from transformers import AutoModel
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModel.from_pretrained(encoder_path, **kw).to(device).eval()
        vectors = np.zeros((len(texts), model.config.hidden_size), np.float16)
        with torch.no_grad():
            for i in range(0, len(texts), 512):
                batch = tokenizer(list(texts[i:i + 512]), max_length=MAX_TEXT_TOKENS, padding="max_length",
                                  truncation=True, return_tensors="pt").to(device)
                vectors[i:i + 512] = model(**batch).last_hidden_state[:, 0, :].float().cpu().numpy()
    else:
        from transformers import TFAutoModel
        model = TFAutoModel.from_pretrained(encoder_path, from_pt=True, **kw)
        model.trainable = False
        vectors = np.zeros((len(texts), model.config.hidden_size), np.float16)

        @tf.function(reduce_retracing=True)
        def cls_vector(ids, mask):
            return model(input_ids=ids, attention_mask=mask, training=False).last_hidden_state[:, 0, :]

        for i in range(0, len(texts), 512):
            batch = tokenizer(list(texts[i:i + 512]), max_length=MAX_TEXT_TOKENS, padding="max_length",
                              truncation=True, return_tensors="np")
            vectors[i:i + 512] = cls_vector(tf.constant(batch["input_ids"], tf.int32),
                                            tf.constant(batch["attention_mask"], tf.int32)).numpy()
    print(f"Encoded {len(texts):,} distinct records in {time.time() - t0:.0f} s")
    return vectors


text_index, text_table = {}, None
if not args.no_text:
    spec = ENCODERS[args.encoder]
    encoder_path = args.encoder_path or os.environ.get(spec["env"]) or spec["default"]
    if not encoder_path:
        raise SystemExit("SecureDeBERTa: pass --encoder-path or set SECUREDEBERTA_PATH to the local copy of the "
                         "encoder (archived at https://zenodo.org/records/21268753)")
    texts = {name: serialize(df) for name, df in (("train", train_df), ("val", val_df), ("test", test_df))}
    all_texts = np.concatenate([texts["train"], texts["val"], texts["test"]])
    codes, distinct = pd.factorize(all_texts, sort=True)
    distinct = np.asarray(distinct, dtype=object)
    key = hashlib.sha1(("|".join([args.encoder, str(encoder_path)]) + "\x1e".join(distinct)).encode(
        "utf-8", "surrogatepass")).hexdigest()[:16]
    cache_file = Path(args.cache_dir) / f"edge_iiot_{args.encoder}_{key}.npy"
    if cache_file.exists():
        text_table = np.load(cache_file)
        print(f"Loaded cached [CLS] vectors: {cache_file}")
    else:
        text_table = encode_texts(distinct, encoder_path, spec["revision"])
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_file, text_table)
    n_tr, n_va = len(texts["train"]), len(texts["val"])
    text_index = {"train": codes[:n_tr].astype(np.int32), "val": codes[n_tr:n_tr + n_va].astype(np.int32),
                  "test": codes[n_tr + n_va:].astype(np.int32)}

# ======================================================================================================
# Model
# ======================================================================================================
reg = keras.regularizers.L2(L2_WEIGHT)


class AttentionGatedFusion(L.Layer):
    """Projects each pathway to a common space, attends from their mean to the pathway tokens (4 heads), adds the
    query back with layer normalization, applies a Swish feed-forward block and a sigmoid gate."""
    def __init__(self, units, heads, **kw):
        super().__init__(**kw)
        self.units, self.heads = units, heads

    def build(self, shapes):
        self.proj = [L.Dense(self.units, activation="swish", kernel_regularizer=reg) for _ in shapes]
        self.mha = L.MultiHeadAttention(num_heads=self.heads, key_dim=self.units // self.heads, dropout=0.3)
        self.ln1, self.ln2 = L.LayerNormalization(epsilon=1e-6), L.LayerNormalization(epsilon=1e-6)
        self.ffn = L.Dense(self.units, activation="swish", kernel_regularizer=reg)
        self.gate = L.Dense(self.units, activation="sigmoid", kernel_regularizer=reg)
        self.out = L.Dense(self.units, activation="swish", kernel_regularizer=reg)

    def call(self, inputs, training=None):
        tokens = ops.stack([p(x) for p, x in zip(self.proj, inputs)], axis=1)
        query = ops.mean(tokens, axis=1, keepdims=True)
        h = self.ln1(query + self.mha(query=query, value=tokens, key=tokens, training=training))
        h = self.ln2(h + self.ffn(h))
        return self.out(ops.squeeze(h * self.gate(h), axis=1))


class ConcatFusion(L.Layer):
    def __init__(self, units, **kw):
        super().__init__(**kw)
        self.units = units

    def build(self, shapes):
        self.proj = L.Dense(self.units, activation="swish", kernel_regularizer=reg)

    def call(self, inputs):
        return self.proj(ops.concatenate(inputs, axis=-1))


class WeightedAverageFusion(L.Layer):
    def __init__(self, units, **kw):
        super().__init__(**kw)
        self.units = units

    def build(self, shapes):
        self.proj = [L.Dense(self.units, activation="swish", kernel_regularizer=reg) for _ in shapes]
        self.logits = self.add_weight(name="modality_logits", shape=(len(shapes),), initializer="zeros")
        self.out = L.Dense(self.units, activation="swish", kernel_regularizer=reg)

    def call(self, inputs):
        stacked = ops.stack([p(x) for p, x in zip(self.proj, inputs)], axis=1)
        w = ops.cast(ops.reshape(ops.softmax(self.logits), (1, len(self.proj), 1)), stacked.dtype)
        return self.out(ops.sum(stacked * w, axis=1))


inputs, branches = {}, []
# numerical pathway: multiscale 1D CNN
num_in = keras.Input((len(NUMERIC_FIELDS),), name="numeric")
inputs["numeric"] = num_in
x = L.Reshape((len(NUMERIC_FIELDS), 1))(num_in)
x = L.Concatenate()([L.Conv1D(128, k, activation="swish", padding="same")(x) for k in (3, 5, 7)])
x = L.Dropout(0.2)(L.BatchNormalization()(x))
x = L.Multiply()([x, L.Conv1D(1, 1, activation="sigmoid")(x)])
branches.append(L.GlobalMaxPooling1D()(x))
# categorical pathway: one embedding per field
embedded = []
for c, vocab in vocabularies.items():
    cat_in = keras.Input((1,), dtype="int32", name=f"cat_{c}")
    inputs[f"cat_{c}"] = cat_in
    embedded.append(L.Flatten()(L.Embedding(len(vocab) + 2, EMBEDDING_DIMS[c], embeddings_regularizer=reg)(cat_in)))
branches.append(L.Concatenate()(embedded))
# text pathway: frozen [CLS] vectors looked up by record
if not args.no_text:
    text_in = keras.Input((1,), dtype="int32", name="text_index")
    inputs["text_index"] = text_in
    table = L.Embedding(len(text_table), text_table.shape[1], trainable=False, name=TEXT_TABLE, dtype="float32")
    branches.append(L.Flatten()(table(text_in)))

fusion = {"attention": AttentionGatedFusion(FUSION_UNITS, ATTENTION_HEADS), "concat": ConcatFusion(FUSION_UNITS),
          "average": WeightedAverageFusion(FUSION_UNITS)}[args.fusion]
x = fusion(branches)
# classification head
x = L.Dropout(0.2)(L.BatchNormalization()(L.Dense(512, activation="swish", kernel_regularizer=reg)(x)))
x = L.Multiply()([x, L.Dense(512, activation="sigmoid")(x)])
x = L.Dropout(0.1)(L.Dense(256, activation="swish", kernel_regularizer=reg)(x))
outputs = L.Dense(len(CLASSES), activation="softmax", dtype="float32")(x)
model = keras.Model(inputs=inputs, outputs=outputs)
if text_table is not None:
    model.get_layer(TEXT_TABLE).set_weights([text_table.astype(np.float32)])
print(f"Trainable parameters: {sum(int(np.prod(v.shape)) for v in model.trainable_weights):,}")


def model_inputs(split):
    d = {"numeric": X_num[split]}
    for c in CATEGORICAL_FIELDS:
        d[f"cat_{c}"] = X_cat[split][c].reshape(-1, 1)
    if not args.no_text:
        d["text_index"] = text_index[split].reshape(-1, 1)
    return d

# ======================================================================================================
# Training: three learning-rate phases; the checkpoint with the best validation macro-F1 is kept
# ======================================================================================================
x_train, x_val, x_test = model_inputs("train"), model_inputs("val"), model_inputs("test")
y_train_onehot = keras.utils.to_categorical(y["train"], len(CLASSES)).astype(np.float32)
w_train = (sample_weight_by_class[y["train"]].astype(np.float32) if sample_weight_by_class is not None
           else np.ones(len(y["train"]), np.float32))
selectable = [v for v in model.weights if TEXT_TABLE not in v.path]
best = {"macro_f1": -1.0, "epoch": None, "weights": None}
history = []


class KeepBestValidationMacroF1(keras.callbacks.Callback):
    phase = ""

    def on_epoch_end(self, epoch, logs=None):
        pred = np.argmax(self.model.predict(x_val, batch_size=4096, verbose=0), axis=1)
        score = f1_score(y["val"], pred, labels=list(range(len(CLASSES))), average="macro", zero_division=0)
        history.append({"phase": self.phase, "epoch": epoch + 1, "loss": float(logs.get("loss", np.nan)),
                        "val_accuracy": float(np.mean(pred == y["val"])), "val_macro_f1": float(score)})
        note = ""
        if score > best["macro_f1"]:
            best.update(macro_f1=float(score), epoch=f"{self.phase} {epoch + 1}",
                        weights=[v.numpy().copy() for v in selectable])
            note = "  (best)"
        print(f"  {self.phase} epoch {epoch + 1}: loss {history[-1]['loss']:.4f}  "
              f"val accuracy {history[-1]['val_accuracy']:.4f}  val macro-F1 {score:.4f}{note}")


callback = KeepBestValidationMacroF1()
t0 = time.time()
for phase, epochs, lr in PHASES:
    callback.phase = phase
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=lr, global_clipnorm=1.0),
                  loss=keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
                  jit_compile=False)   # no XLA: its kernels cannot be compiled for compute capability 12.0 with CUDA 12.3
    model.fit(x_train, y_train_onehot, sample_weight=w_train, batch_size=BATCH_SIZE,
              epochs=1 if args.quick_test else epochs, shuffle=True, callbacks=[callback], verbose=2)
for v, value in zip(selectable, best["weights"]):
    v.assign(value)
print(f"Training took {(time.time() - t0) / 60:.1f} min; best checkpoint: {best['epoch']} "
      f"(validation macro-F1 {best['macro_f1']:.4f})")

# Validation probabilities of the selected checkpoint (saved with the test predictions)
val_probs = model.predict(x_val, batch_size=4096, verbose=0).astype(np.float32)
val_macro_f1_restored = float(f1_score(y["val"], np.argmax(val_probs, axis=1), labels=list(range(len(CLASSES))),
                                       average="macro", zero_division=0))
print(f"Validation macro-F1 of the restored checkpoint: {val_macro_f1_restored:.4f}")

# ======================================================================================================
# Test evaluation (once, with the selected checkpoint)
# ======================================================================================================
def evaluate(y_true, y_pred):
    labels = list(range(len(CLASSES)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    wp, wr, wf, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
            "weighted_precision": float(wp), "weighted_recall": float(wr), "weighted_f1": float(wf),
            "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                              "support": int(s[i])} for i, c in enumerate(CLASSES)},
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist()}


probs = model.predict(x_test, batch_size=4096, verbose=0).astype(np.float32)
y_pred = np.argmax(probs, axis=1)
results = evaluate(y["test"], y_pred)
print(f"\nTest accuracy {100 * results['accuracy']:.2f}   macro-F1 {100 * results['macro_f1']:.2f}   "
      f"weighted-F1 {100 * results['weighted_f1']:.2f}   balanced accuracy {100 * results['balanced_accuracy']:.2f}")
for c, m in results["per_class"].items():
    print(f"  {c:<12} precision {100 * m['precision']:6.2f}  recall {100 * m['recall']:6.2f}  "
          f"F1 {100 * m['f1']:6.2f}  n = {m['support']}")

# Optional: test-time perturbations of the numerical and categorical inputs (the text pathway is unchanged)
robustness = None
if args.robustness:
    rng = np.random.default_rng(args.seed)
    robustness = []

    def perturbed_score(name, numeric, categories):
        d = dict(x_test, numeric=numeric, **{f"cat_{c}": categories[c].reshape(-1, 1) for c in CATEGORICAL_FIELDS})
        pred = np.argmax(model.predict(d, batch_size=4096, verbose=0), axis=1)
        m = evaluate(y["test"], pred)
        robustness.append({"perturbation": name, "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                           "weighted_f1": m["weighted_f1"]})
        print(f"  {name:<14} accuracy {100 * m['accuracy']:.2f}  macro-F1 {100 * m['macro_f1']:.2f}")

    perturbed_score("clean", X_num["test"], X_cat["test"])
    for sigma in (0.05, 0.10, 0.25, 0.50):
        noisy = X_num["test"] + rng.normal(0, sigma, X_num["test"].shape).astype(np.float32)
        perturbed_score(f"gaussian_{sigma}", noisy, X_cat["test"])
    for p in (0.1, 0.2, 0.3):
        masked = X_num["test"].copy()
        masked[rng.random(masked.shape) < p] = 0.0
        perturbed_score(f"mask_{p}", masked, X_cat["test"])
    for q in (0.1, 0.2):
        corrupted = {}
        for c, codes in X_cat["test"].items():
            codes = codes.copy()
            flip = rng.random(len(codes)) < q
            codes[flip] = rng.integers(0, len(vocabularies[c]) + 2, int(flip.sum()))
            corrupted[c] = codes
        perturbed_score(f"categorical_{q}", X_num["test"], corrupted)

# ======================================================================================================
# Save predictions and metrics
# ======================================================================================================
out_dir.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out_dir / "predictions.npz", y_true=y["test"].astype(np.int16), y_pred=y_pred.astype(np.int16),
                    probs=probs.astype(np.float32), y_val=y["val"].astype(np.int16), val_probs=val_probs)
# Selected-checkpoint weights: every variable in `selectable` (the frozen text table is excluded; it is the cache file)
np.savez_compressed(out_dir / "checkpoint_weights.npz",
                    **{f"w{i:04d}": np.asarray(w) for i, w in enumerate(best["weights"])})
checkpoint_weights = {
    "file": "checkpoint_weights.npz",
    "variables": [{"array": f"w{i:04d}", "path": v.path, "shape": [int(d) for d in v.shape],
                   "dtype": str(np.asarray(w).dtype)} for i, (v, w) in enumerate(zip(selectable, best["weights"]))],
    "text_table_cache": cache_file.name if text_table is not None else None,
}
summary = {"dataset": "edge_iiot", "run": run_name, "seed": args.seed, "options": vars(args),
           "records": {"train": int(len(train_df)), "train_added_by_oversampling": int((~real).sum()),
                       "validation": int(len(val_df)), "test": int(len(test_df))},
           "selected_checkpoint": best["epoch"], "best_val_macro_f1": best["macro_f1"],
           "val_macro_f1_restored": val_macro_f1_restored, "checkpoint_weights": checkpoint_weights, "epochs": history,
           "test": results, "robustness": robustness}
with open(out_dir / "metrics.json", "w") as f:
    json.dump(summary, f, indent=2)
print(f"Saved predictions and metrics to {out_dir}")
