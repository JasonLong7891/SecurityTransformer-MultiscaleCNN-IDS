"""
Frozen-BERT baseline: re-implementation of the hybrid intrusion detection framework of Algarni et al.

Algarni M, Dahab MY, Alsulami AA, Alturki B, Alsini R. Toward a hybrid intrusion detection framework for IIoT
using a large language model. Sensors 2026;26(4):1231. https://doi.org/10.3390/s26041231

Pipeline (their Algorithm 1 and Table 4):
  record -> text (their Table 2 template) -> frozen bert-base-uncased, 64 tokens, final [CLS] state (768-d)
  -> PCA to 128 dimensions (fitted on training data); numerical fields standardized, Boolean fields as 0/1
  -> cosine similarity to the class prototypes in PCA space
  -> hybrid vector [PCA ; prototype similarities ; numerical fields] -> SMOTE on training data (rho = 0.85, k = 3)
  -> random forest importances -> top 128 features
  -> histogram-based gradient boosting (learning rate 0.06, 500 iterations, depth 12, L2 1e-4, early stopping).
Choices the original paper leaves open: Edge-IIoTset has no protocol column, so PROTO is derived as tcp / udp /
icmp / arp / other from the port, ICMP and ARP fields; numerical fields are the columns that parse as numbers for
at least 99% of the non-placeholder training values; the random forest importances are averaged over 12 forests
of 50 trees, each trained on at most 500,000 rows.

The splits are those of the hybrid model: the TON-IoT files written by data_preparation/prepare_ton_iot.py, and
the per-seed 80/20 stratified split of the Edge-IIoTset file.

Variants:
  full          as described above
  no_hosts      source and destination addresses written as 0.0.0.0 in the text
  model_inputs  TON-IoT only: the 13 input fields of the hybrid model (text: protocol, service, state, ports;
                numerical: the 8 numerical fields and the two ports)
  numeric_only  numerical and Boolean fields only (no text embedding, no prototype similarities)

Usage (stage 1 on a GPU once per dataset and variant, stage 2 on CPU per seed):
    python baselines/frozen_bert_baseline.py embed --dataset ton
    python baselines/frozen_bert_baseline.py fit --dataset ton --seed 42
    python baselines/frozen_bert_baseline.py embed --dataset edge --variant no_hosts
    python baselines/frozen_bert_baseline.py fit --dataset edge --seed 42 --variant no_hosts
"""
import argparse
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path('results/baselines/frozen_bert')
TON_DIR = Path('data')
TON_TRAIN, TON_TEST = 'ton_iot_train.csv', 'ton_iot_test.csv'
EDGE_CSV = Path('data/DNN-EdgeIIoT-dataset.csv')
TON_MAP = {'normal': 'Normal', 'ddos': 'DDoS', 'backdoor': 'Backdoor', 'ransomware': 'Ransomware', 'dos': 'DoS',
           'mitm': 'MITM', 'injection': 'Injection', 'password': 'Password', 'xss': 'XSS', 'scanning': 'Scanning'}
TON_CLASSES = sorted(TON_MAP.values())
EDGE_CLASSES = ['Backdoor', 'DDoS_HTTP', 'DDoS_ICMP', 'DDoS_TCP', 'DDoS_UDP', 'Fingerprinting', 'MITM', 'Normal',
                'Password', 'Port_Scanning', 'Ransomware', 'SQL_injection', 'Uploading', 'Vulnerability_scanner', 'XSS']
PLACEHOLDERS = {'', '-', 'nan', 'none', 'null', '0', '0.0', '(empty)'}
BOOL_VALUES = {'t', 'f', 'true', 'false'}

# Table 2 of Algarni et al. (column names in lower case, '.' and '-' replaced by '_')
TON_CORE = [('PROTO', 'proto'), ('SERVICE', 'service'), ('STATE', 'conn_state'), ('SRC', 'src_ip'),
            ('DST', 'dst_ip'), ('SPORT', 'src_port'), ('DPORT', 'dst_port')]
TON_OPT = [('DNS', 'dns_query'), ('TLS_VER', 'ssl_version'), ('CIPHER', 'ssl_cipher'), ('SUBJ', 'ssl_subject'),
           ('ISSUER', 'ssl_issuer'), ('HTTP_M', 'http_method'), ('URI', 'http_uri'), ('HTTP_VER', 'http_version'),
           ('UA', 'http_user_agent'), ('HTTP_MIME_O', 'http_orig_mime_types'),
           ('HTTP_MIME_R', 'http_resp_mime_types'), ('WEIRD', 'weird_name'), ('WEIRD_A', 'weird_addl')]
EDGE_OPT = [('HTTP_M', 'http_request_method'), ('FULL_URI', 'http_request_full_uri'),
            ('QUERY', 'http_request_uri_query'), ('REFERER', 'http_referer'), ('DNS', 'dns_qry_name'),
            ('MQTT_P', 'mqtt_protoname'), ('TOPIC', 'mqtt_topic'), ('MSG', 'mqtt_msg'),
            ('MSG_DEC', 'mqtt_msg_decoded_as')]
VARIANTS = ('full', 'no_hosts', 'model_inputs', 'numeric_only')
# the 8 numerical fields of the TON-IoT hybrid model and its two port fields
TON13_NUM = ['duration', 'src_pkts', 'dst_pkts', 'src_bytes', 'dst_bytes', 'src_ip_bytes', 'dst_ip_bytes', 'dns_qtype',
             'src_port', 'dst_port']
TON_EXCLUDE = {'ts', 'src_ip', 'dst_ip', 'label', 'type', 'multiclass_label'}
EDGE_EXCLUDE = {'frame_time', 'ip_src_host', 'ip_dst_host', 'arp_src_proto_ipv4', 'arp_dst_proto_ipv4',
                'attack_type', 'attack_label'}


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ data
def load_ton():
    tr = pd.read_csv(TON_DIR / TON_TRAIN, encoding='latin1', low_memory=False)
    te = pd.read_csv(TON_DIR / TON_TEST, encoding='latin1', low_memory=False)
    for df in (tr, te):
        df.columns = df.columns.str.lower().str.replace('-', '_')
    lab = next(c for c in ('type', 'label') if c in tr.columns)
    ytr = tr[lab].map(TON_MAP)
    yte = te[lab].map(TON_MAP)
    if ytr.isna().any() or yte.isna().any():
        sys.exit('unmapped TON-IoT labels')
    idx = {c: k for k, c in enumerate(TON_CLASSES)}
    return tr, te, ytr.map(idx).to_numpy(np.int64), yte.map(idx).to_numpy(np.int64)


def load_edge():
    df = pd.read_csv(EDGE_CSV, low_memory=False)
    df.columns = (df.columns.str.strip().str.lower().str.replace('.', '_', regex=False).str.replace('-', '_'))
    if 'attack_label' in df.columns:
        df = df.drop(columns=['attack_label'])
    df['attack_type'] = df['attack_type'].astype(str).str.strip()
    df = df[df['attack_type'].isin(EDGE_CLASSES)].reset_index(drop=True)
    df = df.dropna(subset=['attack_type']).reset_index(drop=True)
    idx = {c: k for k, c in enumerate(EDGE_CLASSES)}
    return df, df['attack_type'].map(idx).to_numpy(np.int64)


def edge_split(y, seed):
    """Row positions of the per-seed 80/20 split used by models/hybrid_ids_edge_iiot.py."""
    from sklearn.model_selection import train_test_split
    return train_test_split(np.arange(len(y)), test_size=0.20, random_state=seed, stratify=y)


# ------------------------------------------------------------------ record -> text (Table 2)
def _clean(s):
    return s.astype(str).str.strip().str.lower().str.replace(r'\s+', ' ', regex=True)


def _is_ph(s):
    return s.isin(PLACEHOLDERS)


def _num(df, col):
    if col not in df.columns:
        return pd.Series(np.zeros(len(df)), index=df.index)
    return pd.to_numeric(df[col].astype(str).str.replace("'", '').str.strip(), errors='coerce').fillna(0)


def _port(df, col):
    if col not in df.columns:
        return pd.Series(['0'] * len(df), index=df.index)
    return _num(df, col).round().astype(np.int64).astype(str)


_DECIMAL = r'[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?'
MAX_NUMBER_LEN = 64


def to_number(s):
    """Plain decimal strings of at most 64 characters, parsed with float() (each distinct string once); every other
    value is NaN."""
    s = s.astype(str)
    ok = ((s.str.len() <= MAX_NUMBER_LEN) & s.str.fullmatch(_DECIMAL).fillna(False)).to_numpy(bool)
    out = np.full(len(s), np.nan)
    if ok.any():
        codes, uniq = pd.factorize(s.to_numpy(object)[ok])
        out[ok] = np.array([float(u) for u in uniq], dtype=np.float64)[codes]
    return pd.Series(out, index=s.index)


def _host(df, col, variant):
    if variant == 'no_hosts':
        return pd.Series(['0.0.0.0'] * len(df), index=df.index)
    return _clean(df.get(col, pd.Series([''] * len(df), index=df.index)))


def _tag(name, s, optional):
    if optional:
        return pd.Series(np.where(_is_ph(s), '', '[' + name + '=' + s + ']'), index=s.index)
    return '[' + name + '=' + s.where(~s.isin({'-', 'nan', 'none', 'null'}), '') + ']'


def text_ton(df, variant='full'):
    parts = []
    for name, col in TON_CORE:
        if variant == 'model_inputs' and col in ('src_ip', 'dst_ip'):
            continue
        if col in ('src_port', 'dst_port'):
            s = _port(df, col)
        elif col in ('src_ip', 'dst_ip'):
            s = _host(df, col, variant)
        else:
            s = _clean(df.get(col, pd.Series([''] * len(df))))
        parts.append(_tag(name, s, optional=False))
    for name, col in TON_OPT:
        if col in df.columns and variant != 'model_inputs':
            parts.append(_tag(name, _clean(df[col]), optional=True))
    out = parts[0]
    for p in parts[1:]:
        out = out + ' ' + p
    return out.str.replace(r'\s+', ' ', regex=True).str.strip()


def edge_proto(df):
    tcp = (_num(df, 'tcp_srcport') > 0) | (_num(df, 'tcp_dstport') > 0)
    udp = _num(df, 'udp_port') > 0
    icmp = (_num(df, 'icmp_checksum') > 0) | (_num(df, 'icmp_seq_le') > 0)
    arp = _num(df, 'arp_opcode') > 0
    return pd.Series(np.select([tcp, udp, icmp, arp], ['tcp', 'udp', 'icmp', 'arp'], 'other'), index=df.index)


def text_edge(df, variant='full'):
    if variant == 'model_inputs':
        sys.exit('variant model_inputs is defined for TON-IoT only')
    tcp_s, tcp_d, udp = _port(df, 'tcp_srcport'), _port(df, 'tcp_dstport'), _port(df, 'udp_port')
    sport = tcp_s.where(tcp_s != '0', udp)
    dport = tcp_d.where(tcp_d != '0', udp)
    parts = [_tag('PROTO', edge_proto(df), False),
             _tag('SRC', _host(df, 'ip_src_host', variant), False),
             _tag('DST', _host(df, 'ip_dst_host', variant), False),
             _tag('SPORT', sport, False), _tag('DPORT', dport, False)]
    for name, col in EDGE_OPT:
        if col in df.columns:
            parts.append(_tag(name, _clean(df[col]), optional=True))
    out = parts[0]
    for p in parts[1:]:
        out = out + ' ' + p
    return out.str.replace(r'\s+', ' ', regex=True).str.strip()


# ------------------------------------------------------------------ numeric fields
def numeric_columns(train, exclude, text_cols):
    """Columns that parse as numeric for >= 99% of non-placeholder training values, or are Boolean-like."""
    num, boo = [], []
    for col in train.columns:
        if col in exclude or col in text_cols:
            continue
        s = train[col].astype(str).str.replace("'", '').str.strip().str.lower()
        vals = s[~s.isin({'', '-', 'nan', 'none', 'null'})]
        if len(vals) == 0:
            continue
        uniq = set(vals.unique()[:50])
        if uniq <= BOOL_VALUES:
            boo.append(col)
            continue
        if to_number(vals).notna().mean() >= 0.99:
            num.append(col)
    return num, boo


def numeric_matrix(df, num, boo):
    cols = []
    for c in num:
        cols.append(to_number(df[c].astype(str).str.replace("'", '').str.strip()).fillna(0).to_numpy(np.float64))
    for c in boo:
        cols.append(df[c].astype(str).str.strip().str.lower().isin({'t', 'true'}).to_numpy(np.float64))
    return np.column_stack(cols) if cols else np.zeros((len(df), 0))


# ------------------------------------------------------------------ stage 1: frozen-BERT embeddings (GPU)
def suffix(variant):
    return '' if variant == 'full' else f'_{variant}'


def embed(dataset, bert_path, batch, variant='full'):
    if variant == 'numeric_only':
        sys.exit('variant numeric_only uses no embedding')
    import tensorflow as tf
    from transformers import AutoTokenizer, TFAutoModel
    OUT.mkdir(parents=True, exist_ok=True)
    if dataset == 'ton':
        tr, te, ytr, yte = load_ton()
        texts = pd.concat([text_ton(tr, variant), text_ton(te, variant)], ignore_index=True)
        meta = {'n_train': len(tr), 'n_test': len(te),
                'files': {TON_TRAIN: sha256(TON_DIR / TON_TRAIN), TON_TEST: sha256(TON_DIR / TON_TEST)}}
    else:
        df, y = load_edge()
        texts = text_edge(df, variant)
        meta = {'n_rows': len(df), 'files': {str(EDGE_CSV): sha256(EDGE_CSV)}}
    log(f"{dataset}: {len(texts):,} texts; examples:\n  " + "\n  ".join(texts.sample(5, random_state=0).tolist()))
    tok = AutoTokenizer.from_pretrained(bert_path)
    try:
        model = TFAutoModel.from_pretrained(bert_path)
    except Exception:
        model = TFAutoModel.from_pretrained(bert_path, from_pt=True)
    model.trainable = False
    n = len(texts)
    stem = f'{dataset}{suffix(variant)}'
    emb = np.lib.format.open_memmap(OUT / f'{stem}_cls.npy', mode='w+', dtype=np.float16, shape=(n, 768))

    @tf.function(reduce_retracing=True)
    def cls(ids, mask, tt):
        return model(input_ids=ids, attention_mask=mask, token_type_ids=tt, training=False).last_hidden_state[:, 0, :]

    t0 = time.time()
    chunk = 200_000
    for a in range(0, n, chunk):
        enc = tok(texts.iloc[a:a + chunk].tolist(), max_length=64, padding='max_length', truncation=True,
                  return_tensors='np')
        ids, mask = enc['input_ids'].astype(np.int32), enc['attention_mask'].astype(np.int32)
        tt = enc.get('token_type_ids', np.zeros_like(ids)).astype(np.int32)
        for b in range(0, len(ids), batch):
            emb[a + b:a + b + len(ids[b:b + batch])] = cls(ids[b:b + batch], mask[b:b + batch],
                                                           tt[b:b + batch]).numpy().astype(np.float16)
        log(f"  {min(a + chunk, n):,}/{n:,} rows, {time.time() - t0:.0f}s")
    emb.flush()
    meta.update({'dataset': dataset, 'variant': variant, 'encoder': str(bert_path), 'max_len': 64, 'embedding': 'final [CLS] state, '
                 'stored as float16', 'seconds': round(time.time() - t0, 1), 'transformers': __import__(
                     'transformers').__version__, 'tensorflow': tf.__version__,
                 'text_examples': texts.head(20).tolist()})
    json.dump(meta, open(OUT / f'{stem}_cls_meta.json', 'w'), indent=2)
    log(f"saved {OUT / f'{stem}_cls.npy'}")


# ------------------------------------------------------------------ stage 2: PCA, ProtoSim, SMOTE, RF top-K, HGB (CPU)
def rf_importances(X, y, seed, threads, n_forests=12, trees=50, max_rows=500_000):
    from sklearn.ensemble import RandomForestClassifier
    imp = np.zeros(X.shape[1])
    for i in range(n_forests):
        rf = RandomForestClassifier(n_estimators=trees, bootstrap=True, max_samples=min(max_rows, len(y)),
                                    n_jobs=threads, random_state=seed * 1000 + i)
        rf.fit(X, y)
        imp += rf.feature_importances_
        del rf
    return imp / n_forests


def fit(dataset, seed, threads, emb_path=None, variant='full'):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
    from imblearn.over_sampling import SMOTE
    import sklearn
    import imblearn
    t_start = time.time()
    if variant == 'model_inputs' and dataset != 'ton':
        sys.exit('variant model_inputs is defined for TON-IoT only')
    use_text = variant != 'numeric_only'
    emb = np.load(emb_path or OUT / f'{dataset}{suffix(variant)}_cls.npy', mmap_mode='r') if use_text else None
    if dataset == 'ton':
        tr, te, ytr, yte = load_ton()
        if use_text and emb.shape[0] != len(tr) + len(te):
            sys.exit('embedding rows do not match the TON-IoT files')
        if use_text:
            etr, ete = np.asarray(emb[:len(tr)], np.float32), np.asarray(emb[len(tr):], np.float32)
        classes, exclude, text_cols = TON_CLASSES, TON_EXCLUDE, {c for _, c in TON_CORE + TON_OPT} - {'src_port', 'dst_port'}
        split = 'training file -> ' + TON_TEST
    else:
        df, y = load_edge()
        if use_text and emb.shape[0] != len(df):
            sys.exit('embedding rows do not match the Edge-IIoTset CSV')
        itr, ite = edge_split(y, seed)
        tr, te = df.iloc[itr].reset_index(drop=True), df.iloc[ite].reset_index(drop=True)
        ytr, yte = y[itr], y[ite]
        if use_text:
            etr, ete = np.asarray(emb[itr], np.float32), np.asarray(emb[ite], np.float32)
        classes, exclude, text_cols = EDGE_CLASSES, EDGE_EXCLUDE, {c for _, c in EDGE_OPT}
        split = f'80/20 stratified, random_state={seed}'
        del df
    C = len(classes)
    log(f"{dataset} seed {seed} variant {variant}: train {len(ytr):,}, test {len(yte):,}")

    if use_text:
        pca = PCA(n_components=128, random_state=seed).fit(etr)
        ztr, zte = pca.transform(etr).astype(np.float32), pca.transform(ete).astype(np.float32)
        cev = float(pca.explained_variance_ratio_.sum())
        del etr, ete
        protos = np.stack([ztr[ytr == c].mean(axis=0) for c in range(C)])

        def protosim(z):
            return (z @ protos.T) / (np.linalg.norm(z, axis=1, keepdims=True) * np.linalg.norm(protos, axis=1) + 1e-12)
    else:
        cev = None
    log("PCA done" if use_text else "no text features (numeric_only)")

    if variant == 'model_inputs':
        num, boo = list(TON13_NUM), []
    else:
        num, boo = numeric_columns(tr, exclude, text_cols)
    scaler = StandardScaler().fit(numeric_matrix(tr, num, boo))
    xtr = scaler.transform(numeric_matrix(tr, num, boo)).astype(np.float32)
    xte = scaler.transform(numeric_matrix(te, num, boo)).astype(np.float32)
    if use_text:
        names = [f'pca_{i}' for i in range(128)] + [f'protosim_{c}' for c in classes] + num + boo
        Ftr = np.hstack([ztr, protosim(ztr).astype(np.float32), xtr])
        Fte = np.hstack([zte, protosim(zte).astype(np.float32), xte])
        del ztr, zte
        log(f"hybrid features: {Ftr.shape[1]} (128 PCA, {C} ProtoSim, {len(num) + len(boo)} numeric); PCA CEV {cev:.4f}")
    else:
        names = num + boo
        Ftr, Fte = xtr, xte
        log(f"numeric features: {Ftr.shape[1]}")
    del xtr, xte, tr, te

    counts = np.bincount(ytr, minlength=C)
    target = {c: int(max(counts[c], math.ceil(0.85 * counts.max()))) for c in range(C)}
    strategy = {c: t for c, t in target.items() if t > counts[c]}
    t0 = time.time()
    Fsm, ysm = SMOTE(sampling_strategy=strategy, k_neighbors=3, random_state=seed).fit_resample(Ftr, ytr)
    Fsm = Fsm.astype(np.float32, copy=False)
    del Ftr
    log(f"SMOTE: {len(ytr):,} -> {len(ysm):,} rows ({time.time() - t0:.0f}s)")

    t0 = time.time()
    K = min(128, Fsm.shape[1])
    if Fsm.shape[1] > K:
        imp = rf_importances(Fsm, ysm, seed, threads)
        sel = np.sort(np.argsort(-imp, kind='stable')[:K])
        log(f"RF top-{K} selected ({time.time() - t0:.0f}s)")
    else:
        sel = np.arange(Fsm.shape[1])
        log(f"{Fsm.shape[1]} features, not more than K = 128: all kept, no Random Forest ranking needed")
    Fsel = np.ascontiguousarray(Fsm[:, sel])
    del Fsm

    t0 = time.time()
    hgb = HistGradientBoostingClassifier(learning_rate=0.06, max_iter=500, max_depth=12, l2_regularization=1e-4,
                                         early_stopping=True, random_state=seed)
    hgb.fit(Fsel, ysm)
    t_fit = time.time() - t0
    del Fsel
    t0 = time.time()
    probs = hgb.predict_proba(np.ascontiguousarray(Fte[:, sel]))
    t_pred = time.time() - t0
    yhat = probs.argmax(axis=1)

    run = OUT / f'{dataset}{suffix(variant)}_seed{seed}'
    run.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(run / f'test_predictions_seed{seed}.npz', y_true=yte, y_pred=yhat,
                        y_probs=probs.astype(np.float32))
    p, r, f, s = precision_recall_fscore_support(yte, yhat, labels=list(range(C)), zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(yte, yhat, average='weighted', zero_division=0)
    res = {'method': 'frozen-BERT baseline (re-implementation of Algarni et al.)',
           'variant': variant, 'dataset': dataset, 'seed': seed, 'split': split, 'n_train': int(len(ytr)), 'n_test': int(len(yte)),
           'accuracy': 100 * accuracy_score(yte, yhat), 'weighted_precision': 100 * pw, 'weighted_recall': 100 * rw,
           'weighted_f1': 100 * fw, 'macro_f1': 100 * f1_score(yte, yhat, average='macro'),
           'per_class_f1': {c: 100 * float(f[k]) for k, c in enumerate(classes)},
           'support': {c: int(s[k]) for k, c in enumerate(classes)},
           'pca_cev': cev, 'numeric_columns': num, 'boolean_columns': boo,
           'smote_rows': int(len(ysm)), 'selected_features': [names[i] for i in sel],
           'hgb_iterations': int(hgb.n_iter_), 'hgb_fit_seconds': round(t_fit, 1),
           'hgb_predict_ms_per_record': round(1000 * t_pred / len(yte), 5),
           'total_seconds': round(time.time() - t_start, 1),
           'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
                        'sklearn': sklearn.__version__, 'imblearn': imblearn.__version__}}
    json.dump(res, open(run / 'results.json', 'w'), indent=2)
    log(f"{dataset}{suffix(variant)} seed {seed}: acc {res['accuracy']:.2f}  wF1 {res['weighted_f1']:.2f}  "
        f"macro-F1 {res['macro_f1']:.2f}  ({res['total_seconds']:.0f}s) -> {run}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['embed', 'fit'])
    ap.add_argument('--dataset', choices=['ton', 'edge'], required=True)
    ap.add_argument('--seed', type=int)
    ap.add_argument('--bert', default=os.environ.get('BERT_BASE_PATH', 'bert-base-uncased'))
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--threads', type=int, default=32)
    ap.add_argument('--emb', help='embedding file (default results/baselines/frozen_bert/<dataset>[_<variant>]_cls.npy)')
    ap.add_argument('--variant', choices=VARIANTS, default='full')
    a = ap.parse_args()
    if a.stage == 'embed':
        embed(a.dataset, a.bert, a.batch, a.variant)
    else:
        if a.seed is None:
            ap.error('fit needs --seed')
        fit(a.dataset, a.seed, a.threads, a.emb, a.variant)
