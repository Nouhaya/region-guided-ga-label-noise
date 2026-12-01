"""Baselines on cached SBERT embeddings: clean-label oracle vs. noisy labels, no correction.

For every seed, classifier and scenario the classifier is trained on the TRAIN embeddings
(clean labels, or labels with injected noise) and scored on the clean VAL and TEST sets.
Nothing is tuned on val or test: hyper-parameters are fixed defaults, so both splits are
pure reporting sets here.

Metrics (per split): accuracy, macro-F1, class-1 F1 / precision / recall, ROC-AUC.
Noise draws depend on the seed, so use several seeds (--seeds 42 43 44 45 46) and read the
mean +/- std; one draw on the small Reddit splits (246 val / 370 test) is very noisy.

Outputs in F:\\nouha\\results\\baselines\\ :
    <dataset>_runs.csv     one row per (seed, classifier, scenario, split)
    <dataset>_summary.csv  mean/std over seeds
    <dataset>_config.json

Usage (from F:\\nouha, venv active):
    python src\\baseline_classifier.py --dataset twitter --seeds 42 43 44 45 46
    python src\\baseline_classifier.py --dataset reddit --modes symmetric asymmetric region
    python src\\baseline_classifier.py --dataset twitter --clf logreg linsvm mlp
"""
from __future__ import annotations

import argparse
import json
import random
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

import config
import noise_injection as ni

BASELINE_DIR = config.RESULTS_DIR / "baselines"
METRICS = ["accuracy", "macro_f1", "f1_class1", "precision_class1", "recall_class1", "roc_auc"]


def make_classifier(name: str, seed: int):
    if name == "logreg":
        return LogisticRegression(C=1.0, max_iter=2000, random_state=seed)
    if name == "linsvm":
        return LinearSVC(C=1.0, max_iter=5000, random_state=seed)
    if name == "mlp":
        return MLPClassifier(hidden_layer_sizes=(128,), early_stopping=True, max_iter=200,
                             random_state=seed)
    raise ValueError(f"unknown classifier {name!r}")


def _scores(clf, X):
    return clf.predict_proba(X)[:, 1] if hasattr(clf, "predict_proba") else clf.decision_function(X)


def compute_metrics(y_true, y_pred, score) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "f1_class1": f1_score(y_true, y_pred, pos_label=1),
        "precision_class1": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall_class1": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "roc_auc": roc_auc_score(y_true, score),
    }


def run(dataset, clfs, modes, etas, seeds, asym_ratio, region_weights, k, q_rho, tau_A):
    data = ni.load_dataset(dataset)
    Xtr, ytr_clean = data["train"]["X"], data["train"]["y"]
    evals = {s: (data[s]["X"], data[s]["y"]) for s in ("val", "test")}
    y_ref = {s: v[1].copy() for s, v in evals.items()}
    rows = []

    for seed in seeds:
        random.seed(seed)
        np.random.seed(seed)
        scenarios = [("clean", "none", 0.0, ytr_clean, np.zeros(len(ytr_clean), bool))]
        for mode in modes:
            for eta in etas:
                y_noisy, is_cor = ni.make_noisy_labels(
                    ytr_clean, Xtr, mode, eta, seed, asym_ratio, region_weights, k, q_rho, tau_A)
                scenarios.append(("noisy", mode, eta, y_noisy, is_cor))

        for scen, mode, eta, y_tr, is_cor in scenarios:
            assert np.array_equal(is_cor, y_tr != ytr_clean)
            for clf_name in clfs:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    clf = make_classifier(clf_name, seed).fit(Xtr, y_tr)
                for split, (X, y) in evals.items():
                    m = compute_metrics(y, clf.predict(X), _scores(clf, X))
                    rows.append({"dataset": dataset, "seed": seed, "classifier": clf_name,
                                 "scenario": scen, "mode": mode, "eta": eta,
                                 "actual_noise_rate": round(float(is_cor.mean()), 4),
                                 "split": split, **m})
        print(f"seed {seed} done ({len(scenarios)} scenarios x {len(clfs)} classifier(s))")

    for s in evals:  # val/test labels must be exactly what prepare_data produced
        assert np.array_equal(evals[s][1], y_ref[s]), f"{s} labels were modified"

    runs = pd.DataFrame(rows)
    keys = ["dataset", "classifier", "scenario", "mode", "eta", "split"]
    g = runs.groupby(keys, sort=False)[METRICS + ["actual_noise_rate"]]
    summary = g.mean().add_suffix("_mean").join(g.std(ddof=0).add_suffix("_std")).reset_index()
    summary.insert(len(keys), "n_seeds", runs.groupby(keys, sort=False)["seed"].nunique().values)
    return runs, summary


def print_summary(summary: pd.DataFrame, split: str = "test") -> None:
    s = summary[summary["split"] == split].copy()
    s["scenario_label"] = np.where(s["scenario"] == "clean", "clean (oracle)",
                                   s["mode"] + " eta=" + s["eta"].astype(str))
    for clf, d in s.groupby("classifier", sort=False):
        print(f"\n--- {clf}, {split} set (mean +/- std over seeds) ---")
        out = pd.DataFrame({
            "scenario": d["scenario_label"],
            "acc": d["accuracy_mean"].round(4).astype(str) + " +/- " + d["accuracy_std"].round(4).astype(str),
            "macro_F1": d["macro_f1_mean"].round(4).astype(str) + " +/- " + d["macro_f1_std"].round(4).astype(str),
            "F1_class1": d["f1_class1_mean"].round(4).astype(str) + " +/- " + d["f1_class1_std"].round(4).astype(str),
            "AUC": d["roc_auc_mean"].round(4),
        })
        print(out.to_string(index=False))


def main() -> None:
    config.fix_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dataset", choices=["twitter", "reddit"], default="twitter")
    ap.add_argument("--clf", nargs="+", choices=["logreg", "linsvm", "mlp"], default=["logreg"])
    ap.add_argument("--modes", nargs="+", choices=list(ni.MODES), default=["symmetric", "asymmetric"])
    ap.add_argument("--eta", type=float, nargs="+", default=[0.10, 0.20, 0.30, 0.40])
    ap.add_argument("--seeds", type=int, nargs="+", default=[config.SEED])
    ap.add_argument("--asym-ratio", type=float, default=0.5)
    ap.add_argument("--region-weights", default=None, help="'AMB,SPARSE,SAFE' e.g. 8,2,1")
    ap.add_argument("--k", type=int, default=config.K)
    ap.add_argument("--q-rho", type=float, default=config.Q_RHO)
    ap.add_argument("--tau-a", type=float, default=config.TAU_A)
    a = ap.parse_args()

    rw = ni.parse_region_weights(a.region_weights)
    runs, summary = run(a.dataset, a.clf, a.modes, a.eta, a.seeds, a.asym_ratio, rw,
                        a.k, a.q_rho, a.tau_a)
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    runs.to_csv(BASELINE_DIR / f"{a.dataset}_runs.csv", index=False)
    summary.to_csv(BASELINE_DIR / f"{a.dataset}_summary.csv", index=False)
    (BASELINE_DIR / f"{a.dataset}_config.json").write_text(json.dumps({
        "dataset": a.dataset, "classifiers": a.clf, "modes": a.modes, "etas": a.eta,
        "seeds": a.seeds, "asym_ratio": a.asym_ratio,
        "region_weights": rw or ni.DEFAULT_REGION_WEIGHTS,
        "k": a.k, "q_rho": a.q_rho, "tau_A": a.tau_a, "embed_model": config.EMBED_MODEL,
        "max_length": config.MAX_LENGTH}, indent=2), encoding="utf-8")
    print_summary(summary, "test")
    print_summary(summary, "val")
    print(f"\nSaved to {BASELINE_DIR}")


if __name__ == "__main__":
    main()
