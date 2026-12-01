"""Region-guided genetic search for label correction (Stage 3).

Chromosome  C in {0,1}^N over the TRAIN samples. C_i = 1 means "replace y_noisy[i] by alt[i]".
            Start from C = 0 (the noisy labels). Fitness never uses test or is_corrupted.
Operators   mutation + (mu + lambda) survivor selection, as in the PDF (no crossover):
            offspring are mutated copies of parents drawn from the survivors; parents compete with
            their offspring, so the best fitness never drops. Mutation: C_i 0->1 with probability
            p_i, C_i 1->0 with probability eps (revert rate).
            p_i = min(1, m * w_i / sum(w)): w_i is a per-gene weight and m the expected number of
            new flips per offspring, so every variant gets the SAME mutation budget and only
            WHERE the budget goes changes.
Fitness     val_f1 (default): macro-F1 on the clean VAL set of a logistic regression trained on
            (X_train, corrected labels), minus flip_penalty * (#flips / N).
            neigh (label-free, optional): mean k-NN label agreement of the corrected labels, minus
            the same penalty. Beware: it rewards flipping every minority-in-neighbourhood sample.
Variants    flip mode (alt = 1 - y_noisy)                      -- your spec
              unguided_ga        every sample is a gene, uniform weights
              guided_ambiguous   genes = AMBIGUOUS only
              guided_amb_sparse  weights AMBIGUOUS 1.0 / SPARSE 0.25 / SAFE 0.0 (--weights)
            label-propagation mode (alt = y_LP)                -- Sihem's PDF, Algs. 2-8
              lp_ga_region       D = {i : y_LP != y}, weights by region (same as above)
              lp_ga_uniform      same D, uniform weights (my reading of "LP-GA without regions")
              lp_only            apply every y_LP label, no GA (my reading of "plain LP")
            y_LP comes from propagating only the SAFE labels (AMBIGUOUS and SPARSE are masked).
Regions     are estimated on the NOISY labels, as the method would see them.
Smart init  (--no-smart-init to disable) adds starting individuals that flip candidate samples with
            k-NN agreement A_i below 0.2 and below 0.35. Uses no ground truth, but it gives the
            unguided variants some neighbourhood information too.
Honest notes  * VAL drives the search, so val F1 of the best chromosome is optimistic; judge by TEST.
              * Test labels are used only once per run, after the search has ended.
              * Evaluation counts are unique classifier fits (cached chromosomes cost nothing).

Usage (from F:\\nouha, venv active):
    python src\\ga_label_correction.py --dataset twitter --modes symmetric --eta 0.3 --seeds 42 --generations 20
    python src\\ga_label_correction.py --dataset twitter --seeds 42 43 44 45 46
    python src\\ga_label_correction.py --dataset reddit --variants guided_ambiguous lp_ga_region lp_only
"""
from __future__ import annotations

import argparse
import json
import random
import time
import warnings
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import f1_score

import ambiguous_regions as ar
import baseline_classifier as bc
import config
import noise_injection as ni

GA_DIR = config.RESULTS_DIR / "ga"
CORRECTED_DIR = config.PROCESSED_DIR / "corrected"
VARIANTS = ("unguided_ga", "guided_ambiguous", "guided_amb_sparse",
            "lp_ga_uniform", "lp_ga_region", "lp_only")


# --------------------------------------------------------------------------- #
# Label propagation (PDF Algorithms 3 and 4)
# --------------------------------------------------------------------------- #
def label_propagation(X, y_masked, k_g: int = config.K, t_max: int = 200, tol: float = 1e-5,
                      fallback=None, graph=None):
    """Hard-clamped propagation on a symmetrised kNN graph. y_masked == -1 means unlabeled.

    W_ij = 1 if j in N(i) or i in N(j); P = D^-1 W; F <- P F with labelled rows re-clamped.
    Samples the graph never reaches, or that end in an exact tie, keep `fallback`.
    Returns (y_lp, F, n_iterations).
    """
    y_masked = np.asarray(y_masked).astype(int)
    N = len(y_masked)
    _, idx = graph if graph is not None else ar.knn_graph(X, k_g)
    rows = np.repeat(np.arange(N), idx.shape[1])
    A = sp.csr_matrix((np.ones(rows.size), (rows, idx.ravel())), shape=(N, N))
    W = A.maximum(A.T)
    deg = np.asarray(W.sum(axis=1)).ravel()
    P = sp.diags(1.0 / np.maximum(deg, 1.0)) @ W

    labeled = y_masked >= 0
    F0 = np.zeros((N, 2))
    F0[np.flatnonzero(labeled), y_masked[labeled]] = 1.0
    F = F0.copy()
    n_it = 0
    for n_it in range(1, t_max + 1):
        Fn = P @ F
        Fn[labeled] = F0[labeled]
        done = np.abs(Fn - F).max() < tol
        F = Fn
        if done:
            break
    fb = np.asarray(fallback if fallback is not None else np.zeros(N, int)).astype(int)
    decided = (F.max(axis=1) > 0) & (F[:, 0] != F[:, 1])
    return np.where(decided, F.argmax(axis=1), fb), F, n_it


# --------------------------------------------------------------------------- #
# Search space per variant
# --------------------------------------------------------------------------- #
@dataclass
class SearchSpace:
    cand: np.ndarray      # bool (N,) genes that may ever be flipped
    w: np.ndarray         # float (N,) mutation weights (0 outside cand)
    alt: np.ndarray       # int (N,) replacement label if C_i = 1
    run_ga: bool = True


def build_search_space(variant: str, y: np.ndarray, region: np.ndarray, y_lp: np.ndarray,
                       region_w: dict) -> SearchSpace:
    N = len(y)
    rw = np.array([region_w[ar.REGION_NAMES[int(r)]] for r in region], dtype=float)
    D = y_lp != y
    if variant == "unguided_ga":
        return SearchSpace(np.ones(N, bool), np.ones(N), 1 - y)
    if variant == "guided_ambiguous":
        cand = region == ar.AMBIGUOUS
        return SearchSpace(cand, cand.astype(float), 1 - y)
    if variant == "guided_amb_sparse":
        return SearchSpace(rw > 0, rw, 1 - y)
    if variant == "lp_ga_uniform":
        return SearchSpace(D, D.astype(float), y_lp)
    if variant == "lp_ga_region":
        w = rw * D
        return SearchSpace(w > 0, w, y_lp)
    if variant == "lp_only":
        return SearchSpace(D, D.astype(float), y_lp, run_ga=False)
    raise ValueError(f"unknown variant {variant!r}")


# --------------------------------------------------------------------------- #
# Genetic search
# --------------------------------------------------------------------------- #
@dataclass
class GAParams:
    generations: int = 40
    offspring: int = 10          # lambda
    survivors: int = 5           # n
    mutations: float = 40.0      # m: expected new flips per offspring
    revert_rate: float = 0.02    # eps
    flip_penalty: float = 0.05   # fitness -= flip_penalty * flips / N
    patience: int = 15           # stop after this many generations without improvement
    fitness: str = "val_f1"      # or "neigh"
    smart_init: bool = True
    smart_thresholds: tuple = (0.2, 0.35)


class Evaluator:
    """Cached fitness. n_evals counts unique classifier fits (or unique neigh scores)."""

    def __init__(self, X, y, alt, X_val, y_val, idx_k, params: GAParams, seed: int):
        self.X, self.y, self.alt = X, y, alt
        self.X_val, self.y_val, self.idx_k = X_val, y_val, idx_k
        self.p, self.seed, self.N = params, seed, len(y)
        self.cache: dict[bytes, float] = {}
        self.n_evals = 0

    def labels(self, C):
        y2 = self.y.copy()
        y2[C] = self.alt[C]
        return y2

    def __call__(self, C) -> float:
        key = C.tobytes()
        if key in self.cache:
            return self.cache[key]
        y2 = self.labels(C)
        pen = self.p.flip_penalty * float((y2 != self.y).sum()) / self.N
        if self.p.fitness == "neigh":
            f = float((y2[self.idx_k] == y2[:, None]).mean()) - pen
        elif len(np.unique(y2)) < 2:
            f = -1.0
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf = bc.make_classifier("logreg", self.seed).fit(self.X, y2)
            f = float(f1_score(self.y_val, clf.predict(self.X_val), average="macro")) - pen
        self.cache[key] = f
        self.n_evals += 1
        return f


def mutate(C, p, eps, rng):
    out = C.copy()
    out[(~C) & (rng.random(len(C)) < p)] = True
    out[C & (rng.random(len(C)) < eps)] = False
    return out


def _dedupe(pop, fits):
    seen, P, Fi = set(), [], []
    for c, f in zip(pop, fits):
        k = c.tobytes()
        if k not in seen:
            seen.add(k)
            P.append(c)
            Fi.append(f)
    return P, Fi


def evolve(space: SearchSpace, ev: Evaluator, params: GAParams, rng, agreement):
    N = len(space.cand)
    sw = space.w.sum()
    p = np.minimum(1.0, params.mutations * space.w / sw) if sw > 0 else np.zeros(N)

    E = [np.zeros(N, bool)]
    if params.smart_init:
        for thr in params.smart_thresholds:
            E.append(space.cand & (agreement < thr))
    E, _ = _dedupe(E, [0] * len(E))
    fits = [ev(C) for C in E]
    order = np.argsort(-np.array(fits), kind="stable")
    E, fits = [E[i] for i in order], [fits[i] for i in order]

    best, stall = fits[0], 0
    history = [{"gen": 0, "best_fitness": fits[0], "n_evals": ev.n_evals, "best_flips": int(E[0].sum())}]
    for g in range(1, params.generations + 1):
        O = [mutate(E[rng.integers(len(E))], p, params.revert_rate, rng) for _ in range(params.offspring)]
        pool, pf = _dedupe(E + O, fits + [ev(C) for C in O])
        order = np.argsort(-np.array(pf), kind="stable")[: params.survivors]
        E, fits = [pool[i] for i in order], [pf[i] for i in order]
        history.append({"gen": g, "best_fitness": fits[0], "n_evals": ev.n_evals,
                        "best_flips": int(E[0].sum())})
        if fits[0] > best + 1e-9:
            best, stall = fits[0], 0
        else:
            stall += 1
            if stall >= params.patience:
                break
    return E[0], fits[0], history


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def recovery_metrics(y_clean, y_noisy, y_final, is_cor) -> dict:
    flipped = y_final != y_noisy
    tp, nf, nc = int((flipped & is_cor).sum()), int(flipped.sum()), int(is_cor.sum())
    prec = tp / nf if nf else float("nan")
    rec = tp / nc if nc else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if nf and tp else 0.0
    n_clean = int((~is_cor).sum())
    return {"n_flips": nf, "n_correct_flips": tp, "detect_precision": prec, "detect_recall": rec,
            "detect_f1": f1, "false_flip_rate": int((flipped & ~is_cor).sum()) / n_clean if n_clean else float("nan"),
            "noise_rate_before": float(is_cor.mean()), "noise_rate_after": float((y_final != y_clean).mean())}


def evaluate_labels(X, y_labels, evals, seed) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = bc.make_classifier("logreg", seed).fit(X, y_labels)
    out = {}
    for split, (Xs, ys) in evals.items():
        for k, v in bc.compute_metrics(ys, clf.predict(Xs), bc._scores(clf, Xs)).items():
            out[f"{split}_{k}"] = v
    return out


# --------------------------------------------------------------------------- #
# Experiment loop
# --------------------------------------------------------------------------- #
def run_experiment(dataset, modes, etas, seeds, variants, params: GAParams, region_w, asym_ratio,
                   noise_region_weights, k, q_rho, tau_A, k_g, save_labels=True, tag=""):
    data = ni.load_dataset(dataset)
    Xtr, y_clean = data["train"]["X"], data["train"]["y"]
    uid = data["train"]["uid"]
    evals = {s: (data[s]["X"], data[s]["y"]) for s in ("val", "test")}
    y_ref = {s: v[1].copy() for s, v in evals.items()}
    Xval, yval = evals["val"]
    graph = ar.knn_graph(Xtr, max(k, k_g))          # one search reused for regions and LP
    rows, hist_rows = [], []
    GA_DIR.mkdir(parents=True, exist_ok=True)
    CORRECTED_DIR.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        random.seed(seed)
        np.random.seed(seed)
        for mode in modes:
            for eta in etas:
                y_noisy, is_cor = ni.make_noisy_labels(y_clean, Xtr, mode, eta, seed, asym_ratio,
                                                      noise_region_weights, k, q_rho, tau_A)
                saved = ni.NOISY_DIR / f"{dataset}_{mode}_eta{eta}_seed{seed}.csv"
                if saved.exists():
                    s = pd.read_csv(saved)
                    assert np.array_equal(s["label_noisy"].to_numpy(), y_noisy), f"{saved.name} differs"
                res = ar.estimate_regions(Xtr, y_noisy, k, q_rho, tau_A,
                                          graph=(graph[0][:, :k], graph[1][:, :k]))
                masked = np.where(res.region == ar.SAFE, y_noisy, -1)
                y_lp, _, n_it = label_propagation(
                    Xtr, masked, k_g, fallback=y_noisy, graph=(graph[0][:, :k_g], graph[1][:, :k_g]))
                base = {"dataset": dataset, "mode": mode, "eta": eta, "seed": seed}
                print(f"\n=== {dataset} {mode} eta={eta} seed={seed}: true noise {100 * is_cor.mean():.2f}%, "
                      f"|D|={int((y_lp != y_noisy).sum())} LP disagreements ({n_it} LP iterations) ===")

                ref = {}
                for name, labels in (("no_correction", y_noisy), ("clean_oracle", y_clean)):
                    m = evaluate_labels(Xtr, labels, evals, seed)
                    ref[name] = m
                    extra = recovery_metrics(y_clean, y_noisy, labels, is_cor) if name == "no_correction" else {}
                    rows.append({**base, "variant": name, **extra, **m})
                gap = ref["clean_oracle"]["test_macro_f1"] - ref["no_correction"]["test_macro_f1"]

                for vi, variant in enumerate(variants):
                    rng = np.random.default_rng([seed, int(round(eta * 1000)), ni._MODE_CODE[mode], vi])
                    space = build_search_space(variant, y_noisy, res.region, y_lp, region_w)
                    ev = Evaluator(Xtr, y_noisy, space.alt, Xval, yval, graph[1][:, :k], params, seed)
                    t0 = time.time()
                    if space.run_ga and space.cand.any():
                        C, best_fit, hist = evolve(space, ev, params, rng, res.A)
                        gens = hist[-1]["gen"]
                    else:
                        C = space.cand.copy() if not space.run_ga else np.zeros(len(y_noisy), bool)
                        best_fit, hist, gens = float("nan"), [], 0
                    runtime = time.time() - t0
                    y_final = y_noisy.copy()
                    y_final[C] = space.alt[C]

                    m = evaluate_labels(Xtr, y_final, evals, seed)      # test touched only here
                    rec = recovery_metrics(y_clean, y_noisy, y_final, is_cor)
                    ratio = (m["test_macro_f1"] - ref["no_correction"]["test_macro_f1"]) / gap if gap > 0.005 else float("nan")
                    cand_noise = float(is_cor[space.cand].mean()) if space.cand.any() else float("nan")
                    cover = float((space.cand & is_cor).sum() / max(int(is_cor.sum()), 1))
                    rows.append({**base, "variant": variant, "fitness_mode": params.fitness,
                                 "n_candidates": int(space.cand.sum()), "candidate_noise_rate": cand_noise,
                                 "candidate_recall_ceiling": cover, "best_fitness": best_fit,
                                 "n_evals": ev.n_evals, "generations_run": gens,
                                 "runtime_s": round(runtime, 2), "recovery_ratio": ratio, **rec, **m})
                    for h in hist:
                        hist_rows.append({**base, "variant": variant, **h})
                    if save_labels:
                        pd.DataFrame({"uid": uid, "label_clean": y_clean, "label_noisy": y_noisy,
                                      "label_final": y_final, "is_corrupted": is_cor.astype(int),
                                      "flipped": (y_final != y_noisy).astype(int)}).to_csv(
                            CORRECTED_DIR / f"{dataset}_{variant}_{mode}_eta{eta}_seed{seed}{tag}.csv", index=False)
                    print(f"  {variant:<18} flips={rec['n_flips']:>4}  prec={rec['detect_precision']:.2f} "
                          f"rec={rec['detect_recall']:.2f}  false-flip={100 * rec['false_flip_rate']:.1f}%  "
                          f"test macro-F1 {m['test_macro_f1']:.4f} "
                          f"(noisy {ref['no_correction']['test_macro_f1']:.4f}, oracle {ref['clean_oracle']['test_macro_f1']:.4f})  "
                          f"evals={ev.n_evals}  {runtime:.1f}s")

    for s in evals:  # val/test labels must still be exactly what prepare_data produced
        assert np.array_equal(evals[s][1], y_ref[s]), f"{s} labels were modified"
    return pd.DataFrame(rows), pd.DataFrame(hist_rows)


SUMMARY_COLS = ["val_macro_f1", "test_macro_f1", "test_f1_class1", "test_roc_auc", "detect_precision", "detect_recall",
                "false_flip_rate", "noise_rate_after", "recovery_ratio", "n_flips", "n_evals", "runtime_s",
                "candidate_noise_rate", "candidate_recall_ceiling"]


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in SUMMARY_COLS if c in runs.columns]
    g = runs.groupby(["dataset", "mode", "eta", "variant"], sort=False)[cols]
    s = g.mean().add_suffix("_mean").join(g.std(ddof=0).add_suffix("_std")).reset_index()
    s.insert(4, "n_seeds", runs.groupby(["dataset", "mode", "eta", "variant"], sort=False)["seed"].nunique().values)
    return s


def print_summary(summary: pd.DataFrame) -> None:
    for (mode, eta), d in summary.groupby(["mode", "eta"], sort=False):
        print(f"\n--- {mode}, eta={eta} (mean over seeds; test macro-F1 is the headline) ---")
        t = pd.DataFrame({
            "variant": d["variant"],
            "val_macroF1": d["val_macro_f1_mean"].round(4),
            "test_macroF1": d["test_macro_f1_mean"].round(4),
            "+/-": d["test_macro_f1_std"].round(4),
            "recovery": d.get("recovery_ratio_mean", np.nan).round(2),
            "flips": d.get("n_flips_mean", np.nan).round(0),
            "prec": d.get("detect_precision_mean", np.nan).round(2),
            "recall": d.get("detect_recall_mean", np.nan).round(2),
            "false_flip_%": (100 * d.get("false_flip_rate_mean", np.nan)).round(2),
            "noise_after_%": (100 * d.get("noise_rate_after_mean", np.nan)).round(2),
            "evals": d.get("n_evals_mean", np.nan).round(0),
            "sec": d.get("runtime_s_mean", np.nan).round(1),
        })
        print(t.to_string(index=False))


def main() -> None:
    config.fix_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dataset", choices=["twitter", "reddit"], default="twitter")
    ap.add_argument("--modes", nargs="+", choices=list(ni.MODES), default=["symmetric", "asymmetric"])
    ap.add_argument("--eta", type=float, nargs="+", default=[0.10, 0.20, 0.30, 0.40])
    ap.add_argument("--seeds", type=int, nargs="+", default=[config.SEED])
    ap.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    ap.add_argument("--generations", type=int, default=40)
    ap.add_argument("--offspring", type=int, default=10)
    ap.add_argument("--survivors", type=int, default=5)
    ap.add_argument("--mutations", type=float, default=40.0, help="expected new flips per offspring")
    ap.add_argument("--revert-rate", type=float, default=0.02)
    ap.add_argument("--flip-penalty", type=float, default=0.05)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--fitness", choices=["val_f1", "neigh"], default="val_f1")
    ap.add_argument("--no-smart-init", action="store_true")
    ap.add_argument("--weights", default="1.0,0.25,0.0", help="region weights AMBIGUOUS,SPARSE,SAFE")
    ap.add_argument("--k", type=int, default=config.K)
    ap.add_argument("--k-g", type=int, default=config.K, help="neighbours for the label-propagation graph")
    ap.add_argument("--q-rho", type=float, default=config.Q_RHO)
    ap.add_argument("--tau-a", type=float, default=config.TAU_A)
    ap.add_argument("--asym-ratio", type=float, default=0.5)
    ap.add_argument("--noise-region-weights", default=None, help="only for --modes region, e.g. 8,2,1")
    ap.add_argument("--no-save-labels", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for output files, to keep several runs apart")
    a = ap.parse_args()

    wa, ws, wf = (float(x) for x in a.weights.split(","))
    region_w = {"AMBIGUOUS": wa, "SPARSE": ws, "SAFE": wf}
    params = GAParams(a.generations, a.offspring, a.survivors, a.mutations, a.revert_rate,
                      a.flip_penalty, a.patience, a.fitness, not a.no_smart_init)
    runs, hist = run_experiment(
        a.dataset, a.modes, a.eta, a.seeds, a.variants, params, region_w, a.asym_ratio,
        ni.parse_region_weights(a.noise_region_weights), a.k, a.q_rho, a.tau_a, a.k_g,
        save_labels=not a.no_save_labels, tag=a.tag)
    summary = summarise(runs)

    GA_DIR.mkdir(parents=True, exist_ok=True)
    runs.to_csv(GA_DIR / f"{a.dataset}_ga{a.tag}_runs.csv", index=False)
    hist.to_csv(GA_DIR / f"{a.dataset}_ga{a.tag}_history.csv", index=False)
    summary.to_csv(GA_DIR / f"{a.dataset}_ga{a.tag}_summary.csv", index=False)
    (GA_DIR / f"{a.dataset}_ga{a.tag}_config.json").write_text(json.dumps({
        "dataset": a.dataset, "modes": a.modes, "etas": a.eta, "seeds": a.seeds, "variants": a.variants,
        "ga": asdict(params), "region_weights": region_w, "k": a.k, "k_g": a.k_g, "q_rho": a.q_rho,
        "tau_A": a.tau_a, "asym_ratio": a.asym_ratio, "embed_model": config.EMBED_MODEL}, indent=2),
        encoding="utf-8")
    print_summary(summary)
    print(f"\nSaved to {GA_DIR}  (corrected labels: {CORRECTED_DIR})")


if __name__ == "__main__":
    main()
