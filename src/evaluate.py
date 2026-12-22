"""
evaluate.py -- metrics, statistical tests and result tables.

METRICS (all compare generated text with the radiologist's text)
-----------------------------------------------------------------
BLEU-n  : how many n-word phrases of the generated report also appear in the
          real report (precision), with a penalty for being too short.
          BLEU-1 = single words ... BLEU-4 = 4-word phrases (strictest).
          We use the pycocoevalcap implementation, the one used by most
          report-generation papers (e.g. R2Gen), so numbers are comparable
          in style (but not in split -- see paper).
ROUGE-1/2 : overlap of single words / word pairs (F-measure).
ROUGE-L   : longest common subsequence -- rewards correct word ORDER.
LIMITATION: these metrics count words, not medical correctness.
            "no pleural effusion" vs "pleural effusion" scores high
            although the meaning is opposite.

STATISTICS
----------
Every test study gets its own BLEU-4 and ROUGE-L score for each model, so
two models can be compared study-by-study ("paired").
* Paired bootstrap: resample the test studies 10,000 times with
  replacement, and count how often model A is NOT better than model B.
  That fraction is the p-value (one-sided).
* Wilcoxon signed-rank test (scipy): classic non-parametric paired test.
p < 0.05 is the usual threshold for "statistically significant".
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from pycocoevalcap.bleu.bleu import Bleu
from rouge_score import rouge_scorer

from preprocessing import tokenize_for_metrics

_ROUGE = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)


def compute_metrics(references, predictions, per_sample=False):
    refs = {i: [" ".join(tokenize_for_metrics(r))] for i, r in enumerate(references)}
    hyps = {i: [" ".join(tokenize_for_metrics(p)) or "empty"] for i, p in enumerate(predictions)}
    bleu, bleu_each = Bleu(4).compute_score(refs, hyps)
    rouge_each = {"ROUGE-1": [], "ROUGE-2": [], "ROUGE-L": []}
    for i in range(len(references)):
        s = _ROUGE.score(refs[i][0], hyps[i][0])
        rouge_each["ROUGE-1"].append(s["rouge1"].fmeasure)
        rouge_each["ROUGE-2"].append(s["rouge2"].fmeasure)
        rouge_each["ROUGE-L"].append(s["rougeL"].fmeasure)
    out = {f"BLEU-{n + 1}": float(bleu[n]) for n in range(4)}
    out.update({k: float(np.mean(v)) for k, v in rouge_each.items()})
    if per_sample:
        each = {"BLEU-4": np.array(bleu_each[3]), **{k: np.array(v) for k, v in rouge_each.items()}}
        return out, each
    return out


def paired_bootstrap(a, b, n_boot=10000, seed=0):
    """One-sided p-value for H1: mean(a) > mean(b)."""
    a, b = np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    diff = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    return float((diff <= 0).mean())


def wilcoxon_p(a, b):
    d = np.asarray(a) - np.asarray(b)
    if np.allclose(d, 0):
        return 1.0
    return float(wilcoxon(a, b, alternative="greater", zero_method="zsplit").pvalue)


# ----------------------------------------------------------------------
# Tables from saved run folders
# ----------------------------------------------------------------------
METRIC_ORDER = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "ROUGE-1", "ROUGE-2", "ROUGE-L"]


def load_run(results_dir, name):
    with open(os.path.join(results_dir, name, "test_metrics.json")) as f:
        metrics = json.load(f)
    preds = pd.read_csv(os.path.join(results_dir, name, "test_predictions.csv"), dtype={"study_id": str})
    return metrics, preds


def results_table(results_dir, runs):
    """runs: dict {run_name: display label}. Returns a DataFrame of test metrics."""
    rows = []
    for name, label in runs.items():
        if not os.path.exists(os.path.join(results_dir, name, "test_metrics.json")):
            print(f"[skip] {name}: no test_metrics.json yet")
            continue
        m, _ = load_run(results_dir, name)
        rows.append({"Model": label, **{k: m[k] for k in METRIC_ORDER}})
    return pd.DataFrame(rows)


def significance_table(results_dir, pairs, metrics=("BLEU-4", "ROUGE-L")):
    """pairs: list of (run_a, run_b) -> test whether a > b."""
    rows = []
    for a, b in pairs:
        _, pa = load_run(results_dir, a)
        _, pb = load_run(results_dir, b)
        pa, pb = pa.sort_values("study_id"), pb.sort_values("study_id")
        assert list(pa.study_id) == list(pb.study_id), "runs were evaluated on different test sets"
        _, ea = compute_metrics(list(pa.reference), list(pa.prediction.fillna("")), per_sample=True)
        _, eb = compute_metrics(list(pb.reference), list(pb.prediction.fillna("")), per_sample=True)
        for m in metrics:
            rows.append({"A": a, "B": b, "Metric": m,
                         "mean A": ea[m].mean(), "mean B": eb[m].mean(),
                         "p (bootstrap)": paired_bootstrap(ea[m], eb[m]),
                         "p (Wilcoxon)": wilcoxon_p(ea[m], eb[m])})
    return pd.DataFrame(rows)


def to_latex(df, path, caption, label, digits=3):
    """Write an IEEE-style LaTeX table; bold the best value of each metric column."""
    df = df.copy()
    num_cols = [c for c in df.columns if c in METRIC_ORDER]
    best = {c: df[c].max() for c in num_cols}
    for c in num_cols:
        df[c] = [f"\\textbf{{{v:.{digits}f}}}" if np.isclose(v, best[c]) else f"{v:.{digits}f}"
                 for v in df[c]]
    cols = "l" + "c" * (len(df.columns) - 1)
    lines = ["\\begin{table*}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             f"\\begin{{tabular}}{{{cols}}}", "\\hline",
             " & ".join(df.columns) + " \\\\", "\\hline"]
    for _, r in df.iterrows():
        lines.append(" & ".join(str(v) for v in r.values) + " \\\\")
    lines += ["\\hline", "\\end{tabular}", "\\end{table*}"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", path)
