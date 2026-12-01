"""Stage 4 - cross-classifier generalisation test, publication figures and LaTeX tables.

Reads (written by Stage 3, ga_label_correction.py):
    results/ga/<dataset>_ga<tag>_runs.csv                         one row per (mode, eta, seed, variant)
    data_processed/corrected/<dataset>_<variant>_<mode>_eta<eta>_seed<seed><tag>.csv
        columns: uid, label_clean, label_noisy, label_final, is_corrupted, flipped
Embeddings come from the same cache the earlier stages used (cache/*.npy, via noise_injection.load_dataset),
so the splits and row order are identical to the GA runs. Row alignment is asserted (uid + clean labels).

Part 1 - cross-classifier test (results/cross_model/)
    Two classifiers that were NOT used in the GA fitness are trained on every label set
    (clean_oracle, no_correction, unguided_ga, guided_ambiguous, lp_ga_uniform, lp_ga_region, lp_only)
    and scored on the CLEAN test split:
        rbf_svm : SVC(C=2.0, kernel="rbf", class_weight="balanced")
        mlp     : MLPClassifier(hidden_layer_sizes=(128,), max_iter=300, early_stopping=True, random_state=42)
    Output: cross_model_runs.csv (one row per fit; the script RESUMES, finished fits are skipped)
            cross_model_summary.csv (mean and std over seeds)
    The logistic-regression numbers (the GA fitness model) are taken from the Stage 3 runs file.

Part 2 - figures (results/figures/, PNG at 300 DPI and PDF)
    fig1_macro_f1_curves, fig2_precision_vs_false_flip, fig3_cross_classifier

Part 3 - LaTeX (results/tables/, booktabs; needs \\usepackage{booktabs}; all_tables.tex bundles them)

Usage (from F:\\nouha, venv active):
    python src\\stage4_eval_and_plots.py --datasets twitter --modes symmetric --etas 0.3 --seeds 42   # smoke test
    python src\\stage4_eval_and_plots.py --n-jobs 4                                                    # everything
    python src\\stage4_eval_and_plots.py --skip-cross-model                                            # figures/tables only
"""
from __future__ import annotations

import argparse
import itertools
import os
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

import baseline_classifier as bc  # noqa: E402
import config  # noqa: E402
import noise_injection as ni  # noqa: E402

GA_DIR = config.RESULTS_DIR / "ga"
CORRECTED_DIR = config.PROCESSED_DIR / "corrected"
CROSS_DIR = config.RESULTS_DIR / "cross_model"
FIG_DIR = config.RESULTS_DIR / "figures"
TAB_DIR = config.RESULTS_DIR / "tables"

DATASETS = ("twitter", "reddit")
MODES = ("symmetric", "asymmetric")
ETAS = (0.1, 0.2, 0.3, 0.4)
SEEDS = (42, 43, 44, 45, 46)
CROSS_CLFS = ("rbf_svm", "mlp")
ALL_CLFS = ("logreg",) + CROSS_CLFS
CLF_LABEL = {"logreg": "Logistic reg.\n(GA fitness model)", "rbf_svm": "RBF-SVM", "mlp": "MLP"}
CLF_SHORT = {"logreg": "LR", "rbf_svm": "SVM", "mlp": "MLP"}

REFERENCE = ("clean_oracle", "no_correction")
METHODS = ("unguided_ga", "guided_ambiguous", "lp_ga_uniform", "lp_ga_region", "lp_only")
VARIANTS = REFERENCE + METHODS                       # display order everywhere
FIG1_VARIANTS = VARIANTS                             # lp_ga_uniform is kept on purpose, see --help of README
LABEL = {"clean_oracle": "Clean oracle", "no_correction": "No correction", "unguided_ga": "Unguided GA",
         "guided_ambiguous": "Guided GA (ambiguous)", "lp_ga_uniform": "LP-GA (uniform)",
         "lp_ga_region": "LP-GA (region)", "lp_only": "LP only"}
DS_LABEL = {"twitter": "Twitter", "reddit": "Reddit"}

# Colour = identity. Chromatic slots pass scripts/validate_palette.js (CVD dE >= 8, normal dE >= 15);
# grey is the neutral reference (no correction), black the ceiling (oracle). Marker shape is a second
# channel because yellow/sky-blue/pink are low-contrast on white.
COLOR = {"clean_oracle": "#000000", "no_correction": "#7f7f7f", "unguided_ga": "#CC79A7",
         "guided_ambiguous": "#E69F00", "lp_ga_uniform": "#56B4E9", "lp_ga_region": "#0072B2",
         "lp_only": "#009E73"}
MARKER = {"clean_oracle": "*", "no_correction": "o", "unguided_ga": "s", "guided_ambiguous": "^",
          "lp_ga_uniform": "v", "lp_ga_region": "D", "lp_only": "P"}
INK, INK2, GRID = "#222222", "#595959", "#e6e6e6"

PERF = ["accuracy", "macro_f1", "f1_class1"]


# --------------------------------------------------------------------------- #
# Part 1: cross-classifier test
# --------------------------------------------------------------------------- #
def make_cross_clf(name: str):
    if name == "rbf_svm":
        return SVC(C=2.0, kernel="rbf", class_weight="balanced")
    if name == "mlp":
        return MLPClassifier(hidden_layer_sizes=(128,), max_iter=300, early_stopping=True, random_state=42)
    raise ValueError(f"unknown classifier {name!r}")


def corrected_path(dataset, variant, mode, eta, seed, tag=""):
    return CORRECTED_DIR / f"{dataset}_{variant}_{mode}_eta{eta}_seed{seed}{tag}.csv"


_WARNED_UID = set()


def load_group_labels(dataset, mode, eta, seed, uid, y_clean, tag=""):
    """Final labels per variant for one (dataset, mode, eta, seed); no_correction comes from label_noisy."""
    out, y_noisy, missing = {}, None, []
    for v in METHODS:
        p = corrected_path(dataset, v, mode, eta, seed, tag)
        if not p.exists():
            missing.append(v)
            continue
        d = pd.read_csv(p, dtype={"uid": str})
        assert len(d) == len(y_clean), f"{p.name}: {len(d)} rows, expected {len(y_clean)}"
        assert np.array_equal(d["label_clean"].to_numpy(), y_clean), f"{p.name}: label_clean differs from the split"
        if not np.array_equal(d["uid"].to_numpy(), np.asarray(uid).astype(str)):
            if dataset not in _WARNED_UID:
                print(f"  [warn] {dataset}: uid column differs in format from the split; rows matched on clean labels only")
                _WARNED_UID.add(dataset)
        yn = d["label_noisy"].to_numpy().astype(int)
        if y_noisy is None:
            y_noisy = yn
        else:
            assert np.array_equal(y_noisy, yn), f"{p.name}: label_noisy differs between variants"
        out[v] = d["label_final"].to_numpy().astype(int)
    if y_noisy is not None:
        out["no_correction"] = y_noisy
    return out, missing


def _fit_eval(items, Xtr, Xte, yte):
    rows = []
    for meta, y, clf_name in items:
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = make_cross_clf(clf_name).fit(Xtr, y)
        m = bc.compute_metrics(yte, clf.predict(Xte), bc._scores(clf, Xte))
        rows.append({**meta, "classifier": clf_name, **m, "fit_s": round(time.time() - t0, 2)})
    return rows


def run_cross_model(datasets, modes, etas, seeds, clfs, n_jobs, tag=""):
    CROSS_DIR.mkdir(parents=True, exist_ok=True)
    path = CROSS_DIR / "cross_model_runs.csv"
    done = set()
    if path.exists():
        old = pd.read_csv(path)
        done = {(r.dataset, r["mode"], round(float(r.eta), 3), int(r.seed), r.variant, r.classifier)
                for _, r in old.iterrows()}
        print(f"[resume] {len(done)} finished fits found in {path.name}")

    for ds in datasets:
        data = ni.load_dataset(ds)
        Xtr, ytr, uid = data["train"]["X"], data["train"]["y"], data["train"]["uid"]
        Xte, yte = data["test"]["X"], data["test"]["y"]
        jobs, n_missing = [], 0

        def pending(mode, eta, seed, labels):
            items = []
            for v, y in labels.items():
                for c in clfs:
                    key = (ds, mode, round(float(eta), 3), int(seed), v, c)
                    if key not in done:
                        items.append(({"dataset": ds, "mode": mode, "eta": eta, "seed": seed, "variant": v}, y, c))
            return items

        for seed in seeds:          # the oracle does not depend on mode/eta: fit it once per seed
            it = pending("clean", 0.0, seed, {"clean_oracle": ytr})
            if it:
                jobs.append(it)
        for seed, mode, eta in itertools.product(seeds, modes, etas):
            labels, missing = load_group_labels(ds, mode, eta, seed, uid, ytr, tag)
            if missing:
                n_missing += len(missing)
                print(f"  [missing] {ds} {mode} eta={eta} seed={seed}: no corrected labels for {missing}")
            it = pending(mode, eta, seed, labels)
            if it:
                jobs.append(it)

        n_fits = sum(len(j) for j in jobs)
        print(f"\n[{ds}] {len(jobs)} jobs, {n_fits} fits to run ({n_missing} variant files missing)")
        if not jobs:
            continue
        t0 = time.time()
        batch = max(1, n_jobs) * 2
        for b in range(0, len(jobs), batch):
            res = Parallel(n_jobs=n_jobs)(delayed(_fit_eval)(it, Xtr, Xte, yte) for it in jobs[b:b + batch])
            rows = [r for rr in res for r in rr]
            pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
            print(f"  {min(b + batch, len(jobs))}/{len(jobs)} jobs done  ({time.time() - t0:.0f}s)")

    runs = pd.read_csv(path)
    runs = runs.drop_duplicates(["dataset", "mode", "eta", "seed", "variant", "classifier"], keep="last")
    runs.to_csv(path, index=False)
    return runs


def summarise_cross(runs, ddof):
    cols = PERF + ["precision_class1", "recall_class1", "roc_auc"]
    keys = ["dataset", "mode", "eta", "classifier", "variant"]
    s = agg(runs[runs["variant"] != "clean_oracle"], keys, cols, ddof)
    s.to_csv(CROSS_DIR / "cross_model_summary.csv", index=False)
    orc = runs[runs["variant"] == "clean_oracle"]      # shared by all modes/etas (mode == "clean")
    if len(orc):
        agg(orc, keys, cols, ddof).to_csv(CROSS_DIR / "cross_model_oracle_summary.csv", index=False)
    return s


# --------------------------------------------------------------------------- #
# Aggregation helpers
# --------------------------------------------------------------------------- #
def agg(df, keys, cols, ddof):
    cols = [c for c in cols if c in df.columns]
    g = df.groupby(keys, sort=False)[cols]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=ddof).add_suffix("_std"))
    out["n_seeds"] = df.groupby(keys, sort=False)["seed"].nunique()
    return out.reset_index()


def load_ga_runs(datasets, modes, etas, seeds, tag):
    frames = []
    for ds in datasets:
        p = GA_DIR / f"{ds}_ga{tag}_runs.csv"
        if not p.exists():
            print(f"[warn] {p} not found - {ds} skipped in figures/tables")
            continue
        frames.append(pd.read_csv(p))
    if not frames:
        raise SystemExit("no Stage 3 runs files found")
    d = pd.concat(frames, ignore_index=True)
    d["eta"] = d["eta"].round(3)
    d = d[d["dataset"].isin(datasets) & d["mode"].isin(modes) & d["eta"].isin([round(e, 3) for e in etas])
          & d["seed"].isin(seeds)]
    return d


def build_perf(ga, cross):
    """Long table: dataset, mode, eta, seed, variant, classifier, accuracy, macro_f1, f1_class1."""
    g = ga[ga["variant"].isin(VARIANTS)].rename(columns={"test_accuracy": "accuracy", "test_macro_f1": "macro_f1",
                                                          "test_f1_class1": "f1_class1"})
    g = g[["dataset", "mode", "eta", "seed", "variant"] + PERF].assign(classifier="logreg")
    parts = [g]
    if cross is not None and len(cross):
        c = cross.copy()
        c["eta"] = c["eta"].round(3)
        orc, rest = c[c["variant"] == "clean_oracle"], c[c["variant"] != "clean_oracle"]
        cols = ["dataset", "mode", "eta", "seed", "variant", "classifier"] + PERF
        parts.append(rest[cols])
        for (ds, mode, eta) in rest[["dataset", "mode", "eta"]].drop_duplicates().itertuples(index=False):
            o = orc[(orc["dataset"] == ds)].assign(mode=mode, eta=eta)
            parts.append(o[cols])
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------- #
# Part 2: figures
# --------------------------------------------------------------------------- #
def style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#b0b0b0", "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
    })


def save_fig(fig, stem):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {FIG_DIR / (stem + '.png')} (+ .pdf)")


def eta_label(mode):
    return "noise rate $\\eta$" if mode == "symmetric" else "$\\eta$ (0$\\to$1 flip rate; 1$\\to$0 at $\\eta$/2)"


def legend_handles(variants, line=False):
    hs = []
    for v in variants:
        ls = {"clean_oracle": "--", "no_correction": ":"}.get(v, "-") if line else "none"
        hs.append(Line2D([0], [0], color=COLOR[v], marker=MARKER[v], ls=ls, lw=1.6, ms=8 if v == "clean_oracle" else 6,
                         mec="white", mew=0.6, label=LABEL[v]))
    return hs


def fig1(perf, datasets, modes, ddof):
    d = perf[perf["classifier"] == "logreg"]
    fig, axes = plt.subplots(len(datasets), len(modes), figsize=(3.7 * len(modes) + 0.4, 2.9 * len(datasets) + 0.9),
                             sharey="row", squeeze=False)
    for i, ds in enumerate(datasets):
        for j, mode in enumerate(modes):
            ax = axes[i, j]
            sub = d[(d["dataset"] == ds) & (d["mode"] == mode)]
            etas = sorted(sub["eta"].unique())
            for k, v in enumerate(FIG1_VARIANTS):
                s = sub[sub["variant"] == v].groupby("eta")["macro_f1"].agg(["mean", lambda x: x.std(ddof=ddof)])
                s.columns = ["mean", "std"]
                s = s.reindex(etas).fillna({"std": 0.0})
                if s["mean"].isna().all():
                    continue
                x = np.array(etas) + (k - (len(FIG1_VARIANTS) - 1) / 2) * 0.0045
                if v == "clean_oracle":
                    ax.plot(etas, s["mean"], color=COLOR[v], ls="--", lw=1.2, zorder=2)
                    continue
                ax.errorbar(x, s["mean"], yerr=s["std"], color=COLOR[v], marker=MARKER[v], ms=5, lw=1.5,
                            ls=":" if v == "no_correction" else "-", elinewidth=0.9, capsize=2, capthick=0.9,
                            mec="white", mew=0.5, zorder=3)
            ax.set_xticks(etas)
            ax.set_xlim(min(etas) - 0.025, max(etas) + 0.025) if etas else None
            ax.set_title(f"{DS_LABEL[ds]} - {mode}", loc="left")
            if i == len(datasets) - 1:
                ax.set_xlabel(eta_label(mode))
            if j == 0:
                ax.set_ylabel("Test macro-F1")
    fig.legend(handles=legend_handles(FIG1_VARIANTS, line=True), loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save_fig(fig, "fig1_macro_f1_curves")


def fig2(ga, datasets, modes, etas, ddof):
    etas = [e for e in (0.3, 0.4) if e in set(ga["eta"])] or sorted(set(ga["eta"]))[-2:]
    cols = [(ds, m) for ds in datasets for m in modes]
    fig, axes = plt.subplots(len(etas), len(cols), figsize=(2.9 * len(cols) + 0.4, 2.8 * len(etas) + 0.9),
                             squeeze=False)
    for i, eta in enumerate(etas):
        for j, (ds, mode) in enumerate(cols):
            ax = axes[i, j]
            sub = ga[(ga["dataset"] == ds) & (ga["mode"] == mode) & (ga["eta"] == eta)]
            for v in METHODS:
                s = sub[sub["variant"] == v]
                if s.empty:
                    continue
                x, y = 100 * s["false_flip_rate"], 100 * s["detect_precision"]
                ax.errorbar(x.mean(), y.mean(), xerr=x.std(ddof=ddof) if len(x) > 1 else 0,
                            yerr=y.std(ddof=ddof) if len(y) > 1 else 0, color=COLOR[v], marker=MARKER[v], ms=8,
                            mec="white", mew=0.8, ls="none", elinewidth=0.9, capsize=0, zorder=3)
            ax.text(0.03, 0.04, "better: up and left", transform=ax.transAxes, va="bottom", ha="left", color=INK2, fontsize=7.5)
            ax.set_title(f"{DS_LABEL[ds]} - {mode}, $\\eta$={eta}", loc="left")
            if i == len(etas) - 1:
                ax.set_xlabel("False-flip rate (% of clean labels flipped)")
            if j == 0:
                ax.set_ylabel("Flip precision (%)")
    fig.legend(handles=legend_handles(METHODS), loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save_fig(fig, "fig2_precision_vs_false_flip")


def fig3(perf, datasets, modes, ddof):
    etas = [e for e in (0.3, 0.4) if e in set(perf["eta"])]
    cols = [(m, e) for m in modes for e in etas]
    clfs = [c for c in ALL_CLFS if c in set(perf["classifier"])]
    fig, axes = plt.subplots(len(datasets), len(cols), figsize=(2.9 * len(cols) + 0.4, 2.9 * len(datasets) + 0.9),
                             sharey="row", squeeze=False)
    nv = len(VARIANTS)
    for i, ds in enumerate(datasets):
        for j, (mode, eta) in enumerate(cols):
            ax = axes[i, j]
            sub = perf[(perf["dataset"] == ds) & (perf["mode"] == mode) & (perf["eta"] == eta)]
            for ci, c in enumerate(clfs):
                for vi, v in enumerate(VARIANTS):
                    s = sub[(sub["classifier"] == c) & (sub["variant"] == v)]["macro_f1"]
                    if s.empty:
                        continue
                    sd = s.std(ddof=ddof) if len(s) > 1 else 0.0
                    ax.errorbar(ci + (vi - (nv - 1) / 2) * 0.115, s.mean(), yerr=sd, color=COLOR[v], marker=MARKER[v],
                                ms=8 if v == "clean_oracle" else 5.5, mec="white", mew=0.6, ls="none",
                                elinewidth=0.9, capsize=0, zorder=3)
            ax.set_xticks(range(len(clfs)))
            ax.set_xticklabels([CLF_LABEL[c] for c in clfs], fontsize=7.5)
            ax.set_xlim(-0.55, len(clfs) - 0.45)
            ax.grid(axis="x", visible=False)
            ax.set_title(f"{DS_LABEL[ds]} - {mode}, $\\eta$={eta}", loc="left")
            if j == 0:
                ax.set_ylabel("Test macro-F1")
    fig.legend(handles=legend_handles(VARIANTS), loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save_fig(fig, "fig3_cross_classifier")


# --------------------------------------------------------------------------- #
# Part 3: LaTeX tables
# --------------------------------------------------------------------------- #
def cell_tex(m, s, bold):
    if m is None or not np.isfinite(m):
        return "--"
    sd = 0.0 if s is None or not np.isfinite(s) else s
    mean = f"{100 * m:.2f}"
    mean = rf"\textbf{{{mean}}}" if bold else mean
    return rf"{mean}\,{{\scriptsize$\pm${100 * sd:.2f}}}"


def latex_table(caption, label, rows, groups, cell, best_rows, sep_after=()):
    """rows: list of (key, label). groups: list of (title, [(col_key, col_title, higher_is_better)])."""
    ncols = sum(len(g[1]) for g in groups)
    vals = {(r, c[0]): cell(r, c[0]) for r, _ in rows for _, cs in groups for c in cs}
    best = {}
    for _, cs in groups:
        for ck, _, hib in cs:
            xs = [round(100 * vals[(r, ck)][0], 2) for r in best_rows if vals[(r, ck)][0] is not None
                  and np.isfinite(vals[(r, ck)][0])]
            best[ck] = (max(xs) if hib else min(xs)) if xs else None
    L = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3.5pt}",
         rf"\caption{{{caption}}}", rf"\label{{{label}}}", rf"\begin{{tabular}}{{l{'c' * ncols}}}", r"\toprule",
         " & ".join([""] + [rf"\multicolumn{{{len(cs)}}}{{c}}{{{t}}}" for t, cs in groups]) + r" \\"]
    start, cm = 2, []
    for _, cs in groups:
        cm.append(rf"\cmidrule(lr){{{start}-{start + len(cs) - 1}}}")
        start += len(cs)
    L.append(" ".join(cm))
    L.append(" & ".join(["Method"] + [c[1] for _, cs in groups for c in cs]) + r" \\")
    L.append(r"\midrule")
    for r, name in rows:
        cells = []
        for _, cs in groups:
            for ck, _, _ in cs:
                m, s = vals[(r, ck)]
                b = (r in best_rows and m is not None and np.isfinite(m) and best[ck] is not None
                     and round(100 * m, 2) == best[ck])
                cells.append(cell_tex(m, s, b))
        L.append(" & ".join([name] + cells) + r" \\")
        if r in sep_after:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(L) + "\n"


def make_tables(perf, ga, datasets, modes, etas, ddof):
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    pa = agg(perf, ["dataset", "mode", "eta", "classifier", "variant"], PERF, ddof)
    pa.to_csv(TAB_DIR / "all_results_mean_std.csv", index=False)
    P = pa.set_index(["dataset", "mode", "eta", "classifier", "variant"]).to_dict("index")
    ra = agg(ga[ga["variant"].isin(METHODS)], ["dataset", "mode", "eta", "variant"],
             ["detect_precision", "detect_recall", "false_flip_rate"], ddof)
    R = ra.set_index(["dataset", "mode", "eta", "variant"]).to_dict("index")

    def perf_cell(ds, mode, eta, clf, metric="macro_f1"):
        def f(v, _):
            r = P.get((ds, mode, eta, clf, v))
            return (r[f"{metric}_mean"], r[f"{metric}_std"]) if r else (None, None)
        return f

    var_rows = [(v, LABEL[v]) for v in VARIANTS]
    out, names = [], []
    note_asym = (r" For asymmetric noise $\eta$ is the $0\to1$ flip rate; $1\to0$ flips occur at $\eta/2$.")
    for ds in datasets:
        n = int(pa[pa["dataset"] == ds]["n_seeds"].max()) if (pa["dataset"] == ds).any() else 0
        etas_d = sorted(pa[pa["dataset"] == ds]["eta"].unique())
        # Table 1: main results, LR (the GA fitness model)
        groups = [(m.capitalize(), [((m, e), f"$\\eta$={e}", True) for e in etas_d]) for m in modes
                  if (pa[(pa["dataset"] == ds) & (pa["mode"] == m)].shape[0])]
        if groups:
            cell = lambda v, ck, ds=ds: perf_cell(ds, ck[0], ck[1], "logreg")(v, None)  # noqa: E731
            tex = latex_table(
                rf"Test macro-F1 (\%) on {DS_LABEL[ds]} of a logistic-regression classifier trained on the "
                rf"corrected labels (mean $\pm$ std over {n} noise seeds). Bold: best among the non-oracle rows."
                + note_asym, f"tab:main_{ds}", var_rows, groups, cell,
                best_rows=[v for v in VARIANTS if v != "clean_oracle"], sep_after=("clean_oracle", "no_correction"))
            out.append(tex); names.append(f"tab1_main_{ds}.tex")
        for mode in modes:
            e_d = sorted(pa[(pa["dataset"] == ds) & (pa["mode"] == mode)]["eta"].unique())
            if not e_d:
                continue
            # Table 2: recovery quality
            groups = [(f"$\\eta$={e}", [((e, "detect_precision"), "Prec.", True),
                                         ((e, "false_flip_rate"), "FFR", False)]) for e in e_d]

            def rcell(v, ck, ds=ds, mode=mode):
                r = R.get((ds, mode, ck[0], v))
                return (r[f"{ck[1]}_mean"], r[f"{ck[1]}_std"]) if r else (None, None)
            tex = latex_table(
                rf"Label-correction quality on {DS_LABEL[ds]} ({mode} noise, mean $\pm$ std over {n} seeds): flip "
                rf"precision (Prec., higher is better) and false-flip rate (FFR, \% of clean labels flipped, lower is "
                rf"better)." + (note_asym if mode == "asymmetric" else ""), f"tab:recovery_{ds}_{mode}",
                [(v, LABEL[v]) for v in METHODS], groups, rcell, best_rows=list(METHODS))
            out.append(tex); names.append(f"tab2_recovery_{ds}_{mode}.tex")
            # Table 3: cross-classifier
            e3 = [e for e in (0.3, 0.4) if e in e_d]
            clfs = [c for c in ALL_CLFS if any(k[3] == c and k[0] == ds and k[1] == mode for k in P)]
            if e3 and len(clfs) > 1:
                groups = [(f"$\\eta$={e}", [((e, c), CLF_SHORT[c], True) for c in clfs]) for e in e3]

                def ccell(v, ck, ds=ds, mode=mode):
                    return perf_cell(ds, mode, ck[0], ck[1])(v, None)
                tex = latex_table(
                    rf"Cross-classifier generalisation on {DS_LABEL[ds]} ({mode} noise): test macro-F1 (\%) of "
                    rf"logistic regression (LR, the GA fitness model), RBF-SVM and MLP trained on the same corrected "
                    rf"labels (mean $\pm$ std over {n} seeds). The SVM uses balanced class weights; LR and MLP do "
                    rf"not. Bold: best non-oracle row per column.", f"tab:cross_{ds}_{mode}", var_rows, groups, ccell,
                    best_rows=[v for v in VARIANTS if v != "clean_oracle"], sep_after=("clean_oracle", "no_correction"))
                out.append(tex); names.append(f"tab3_cross_model_{ds}_{mode}.tex")
    for name, tex in zip(names, out):
        (TAB_DIR / name).write_text(tex, encoding="utf-8")
        print(f"  saved {TAB_DIR / name}")
    (TAB_DIR / "all_tables.tex").write_text(
        "% requires \\usepackage{booktabs}\n" + "\n".join(out), encoding="utf-8")
    print(f"  saved {TAB_DIR / 'all_tables.tex'}")


# --------------------------------------------------------------------------- #
def main() -> None:
    config.fix_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    ap.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    ap.add_argument("--etas", type=float, nargs="+", default=list(ETAS))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--classifiers", nargs="+", choices=CROSS_CLFS, default=list(CROSS_CLFS))
    ap.add_argument("--n-jobs", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--ga-tag", default="", help="suffix used by ga_label_correction.py --tag (default none)")
    ap.add_argument("--ddof", type=int, choices=[0, 1], default=0,
                    help="0 = population std (as in the earlier logs), 1 = sample std")
    ap.add_argument("--skip-cross-model", action="store_true")
    ap.add_argument("--skip-figures", action="store_true")
    ap.add_argument("--skip-tables", action="store_true")
    a = ap.parse_args()

    ga = load_ga_runs(a.datasets, a.modes, a.etas, a.seeds, a.ga_tag)
    datasets = [d for d in a.datasets if d in set(ga["dataset"])]
    modes = [m for m in a.modes if m in set(ga["mode"])]

    cross = None
    if not a.skip_cross_model:
        run_cross_model(datasets, modes, [round(e, 3) for e in a.etas], a.seeds, a.classifiers, a.n_jobs, a.ga_tag)
    cp = CROSS_DIR / "cross_model_runs.csv"
    if cp.exists():
        cross = pd.read_csv(cp)
        cross["eta"] = cross["eta"].round(3)
        cross = cross[cross["dataset"].isin(datasets) & cross["seed"].isin(a.seeds)
                      & (cross["mode"].isin(modes) | (cross["variant"] == "clean_oracle"))]
        cross = cross[cross["variant"].isin(VARIANTS)]
        cross = cross[(cross["variant"] == "clean_oracle") | cross["eta"].isin([round(e, 3) for e in a.etas])]
        s = summarise_cross(cross, a.ddof)
        t = s[(s["eta"].isin([0.3, 0.4]))][["dataset", "mode", "eta", "classifier", "variant", "macro_f1_mean",
                                            "macro_f1_std", "n_seeds"]]
        print("\nCross-classifier test macro-F1 at eta 0.3/0.4 (mean, std over seeds):")
        print(t.round(4).to_string(index=False))
    else:
        print("[note] no cross-model results yet; figures/tables show logistic regression only")

    perf = build_perf(ga, cross)
    if not a.skip_figures:
        style()
        print("\nFigures:")
        fig1(perf, datasets, modes, a.ddof)
        fig2(ga, datasets, modes, a.etas, a.ddof)
        fig3(perf, datasets, modes, a.ddof)
    if not a.skip_tables:
        print("\nTables:")
        make_tables(perf, ga, datasets, modes, a.etas, a.ddof)


if __name__ == "__main__":
    main()
