"""
Summary tables and paired comparisons from the saved predictions.

  summary    mean and standard deviation over seeds of accuracy, macro-F1 and weighted-F1 for every run folder
  compare    two configurations A and B over the seeds they share: per-seed differences, their mean, a 95%
             t-interval over seeds (variation between training runs), and a paired bootstrap over the test records
             (variation from test-set sampling only)

Usage:
    python analysis/statistics.py summary --results-dir results
    python analysis/statistics.py compare results/ton_iot/securedeberta_attention_smotenc \\
                                          results/ton_iot/debertav3_attention_smotenc --bootstrap 10000
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score


def load_runs(run_dir):
    """{seed: (y_true, y_pred)} for every seed<k>/predictions.npz in a run folder."""
    runs = {}
    for f in sorted(Path(run_dir).glob("seed*/predictions.npz")):
        d = np.load(f)
        runs[int(f.parent.name[4:])] = (d["y_true"].astype(int), d["y_pred"].astype(int))
    return runs


def scores(y_true, y_pred):
    return {"accuracy": 100 * accuracy_score(y_true, y_pred),
            "macro_f1": 100 * f1_score(y_true, y_pred, average="macro", zero_division=0),
            "weighted_f1": 100 * f1_score(y_true, y_pred, average="weighted", zero_division=0)}


def fast_score(y_true, y_pred, k, metric):
    """Accuracy or macro-F1 (in %) from the confusion matrix; used inside the bootstrap."""
    cm = np.bincount(y_true * k + y_pred, minlength=k * k).reshape(k, k).astype(np.float64)
    if metric == "accuracy":
        return 100 * np.trace(cm) / cm.sum()
    tp, support, predicted = np.diag(cm), cm.sum(1), cm.sum(0)
    present = (support + predicted) > 0
    f1 = np.divide(2 * tp, support + predicted, out=np.zeros(k), where=present)
    return 100 * f1[support > 0].mean() if np.any(support > 0) else 0.0


def summary(results_dir):
    rows = []
    for run_dir in sorted({p.parent.parent for p in Path(results_dir).glob("*/*/seed*/predictions.npz")}):
        per_seed = [scores(*v) for v in load_runs(run_dir).values()]
        row = {"dataset": run_dir.parent.name, "run": run_dir.name, "seeds": len(per_seed)}
        for m in ("accuracy", "macro_f1", "weighted_f1"):
            vals = np.array([s[m] for s in per_seed])
            row[m] = f"{vals.mean():.2f} ± {vals.std(ddof=1) if len(vals) > 1 else 0:.2f}"
        rows.append(row)
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(Path(results_dir) / "summary.csv", index=False)


def compare(dir_a, dir_b, n_boot, seed=0):
    a, b = load_runs(dir_a), load_runs(dir_b)
    shared = sorted(set(a) & set(b))
    if not shared:
        raise SystemExit("the two run folders share no seed")
    rng = np.random.default_rng(seed)
    for metric in ("macro_f1", "accuracy"):
        diffs, boot = [], []
        for s in shared:
            (ya, pa), (yb, pb) = a[s], b[s]
            if not np.array_equal(ya, yb):
                raise SystemExit(f"seed {s}: the two runs were evaluated on different test sets")
            diffs.append(scores(ya, pa)[metric] - scores(yb, pb)[metric])
            if n_boot:
                n, k = len(ya), int(max(ya.max(), pa.max(), pb.max())) + 1
                draws = []
                for _ in range(n_boot):
                    i = rng.integers(0, n, n)
                    draws.append(fast_score(ya[i], pa[i], k, metric) - fast_score(ya[i], pb[i], k, metric))
                boot.append(np.array(draws))
        diffs = np.array(diffs)
        mean = diffs.mean()
        line = f"{metric}: per seed {', '.join(f'{d:+.2f}' for d in diffs)} (seeds {shared}); mean {mean:+.2f}"
        if len(diffs) > 1:
            half = stats.t.ppf(0.975, len(diffs) - 1) * diffs.std(ddof=1) / np.sqrt(len(diffs))
            line += f"; 95% interval over seeds [{mean - half:+.2f}, {mean + half:+.2f}]"
        if n_boot:
            pooled = np.mean(boot, axis=0)
            line += (f"; paired bootstrap 95% CI [{np.percentile(pooled, 2.5):+.2f}, "
                     f"{np.percentile(pooled, 97.5):+.2f}]")
        print(line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p_sum = sub.add_parser("summary")
    p_sum.add_argument("--results-dir", default="results")
    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("run_a")
    p_cmp.add_argument("run_b")
    p_cmp.add_argument("--bootstrap", type=int, default=0, help="bootstrap resamples per seed (e.g. 10000)")
    args = parser.parse_args()
    if args.command == "summary":
        summary(args.results_dir)
    else:
        compare(args.run_a, args.run_b, args.bootstrap)
