"""SAFE / AMBIGUOUS / SPARSE region partitioning (Algorithm 2 of the PDF) + diagnostics.

Equations implemented
    r_k(i)  distance from x_i to its k-th nearest neighbour (x_i itself excluded)
    log V_d = (d/2) log(pi) - log Gamma(d/2 + 1)
    l_i     = log k - log N - log V_d - d log r_k(i)          (log kNN density)
    A_i     = (1/k) * sum_{j in N_k(i)} 1[y_j = y_i]          (label agreement)
    tau_rho = q_rho-quantile of {l_i}
    SAFE      if l_i >= tau_rho and A_i >= tau_A
    AMBIGUOUS if l_i >= tau_rho and A_i <  tau_A
    SPARSE    if l_i <  tau_rho

Because tau_rho is a quantile, the SPARSE share is fixed at about q_rho by construction;
only the SAFE/AMBIGUOUS split of the remaining samples depends on (k, tau_A).

Usage (from F:\\nouha, venv active):
    python src\\ambiguous_regions.py --dataset twitter
    python src\\ambiguous_regions.py --dataset twitter --k 15 --q-rho 0.2 --tau-a 0.5
    python src\\ambiguous_regions.py --dataset twitter --sweep

Labels used here are the labels in the chosen split (clean). The method itself applies
this to noisy training labels; no noise is injected at this stage.
"""
from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import gammaln  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

import config  # noqa: E402

SAFE, AMBIGUOUS, SPARSE = 0, 1, 2
REGION_NAMES = {SAFE: "SAFE", AMBIGUOUS: "AMBIGUOUS", SPARSE: "SPARSE"}
REGION_COLORS = {SAFE: "#0072B2", AMBIGUOUS: "#E69F00", SPARSE: "#8c8c8c"}
EPS = 1e-12


# --------------------------------------------------------------------------- #
# Core equations
# --------------------------------------------------------------------------- #
def knn_graph(X: np.ndarray, k_max: int, metric: str = "euclidean") -> tuple[np.ndarray, np.ndarray]:
    """k_max nearest neighbours of every point, each point excluded from its own list.

    Returns (dist, idx), both (N, k_max), sorted by increasing distance. Exact
    duplicates can tie with the point itself, so self is removed by index when
    present and otherwise the farthest of the k_max+1 candidates is dropped.
    """
    N = X.shape[0]
    if k_max >= N:
        raise ValueError(f"k={k_max} must be smaller than the number of samples N={N}")
    nn = NearestNeighbors(n_neighbors=k_max + 1, metric=metric, algorithm="brute", n_jobs=-1).fit(X)
    dist, idx = nn.kneighbors(X)
    is_self = idx == np.arange(N)[:, None]
    keep = ~is_self
    keep[~is_self.any(axis=1), -1] = False  # self missing (tie): drop the farthest instead
    return dist[keep].reshape(N, k_max), idx[keep].reshape(N, k_max)


def log_ball_volume(d: int) -> float:
    """log V_d, the log-volume of the unit d-ball."""
    return 0.5 * d * np.log(np.pi) - gammaln(0.5 * d + 1.0)


def log_density(r_k: np.ndarray, k: int, N: int, d: int) -> tuple[np.ndarray, int]:
    """l_i = log k - log N - log V_d - d log r_k(i). Returns (l, n_zero_radius)."""
    n_zero = int((r_k <= EPS).sum())  # exact duplicates in embedding space
    r = np.maximum(r_k, EPS)
    return np.log(k) - np.log(N) - log_ball_volume(d) - d * np.log(r), n_zero


def label_agreement(y: np.ndarray, idx_k: np.ndarray) -> np.ndarray:
    """A_i = fraction of the k neighbours that share the label of x_i."""
    return (y[idx_k] == y[:, None]).mean(axis=1)


def assign_regions(ell: np.ndarray, A: np.ndarray, q_rho: float, tau_A: float) -> tuple[np.ndarray, float]:
    tau_rho = float(np.quantile(ell, q_rho))
    dense = ell >= tau_rho
    region = np.full(len(ell), SPARSE, dtype=np.int8)
    region[dense & (A >= tau_A)] = SAFE
    region[dense & (A < tau_A)] = AMBIGUOUS
    return region, tau_rho


@dataclass
class RegionResult:
    k: int
    q_rho: float
    tau_A: float
    metric: str
    tau_rho: float
    ell: np.ndarray
    A: np.ndarray
    region: np.ndarray
    idx_k: np.ndarray       # (N, k) neighbour indices
    n_zero_radius: int


def estimate_regions(
    X: np.ndarray,
    y: np.ndarray,
    k: int = config.K,
    q_rho: float = config.Q_RHO,
    tau_A: float = config.TAU_A,
    metric: str = "euclidean",
    graph: tuple[np.ndarray, np.ndarray] | None = None,
) -> RegionResult:
    """Algorithm 2 (EstimateRegions). `graph` lets a sweep reuse one kNN search (k_max >= k)."""
    X = np.asarray(X)
    y = np.asarray(y).astype(int)
    N, d = X.shape
    dist, idx = graph if graph is not None else knn_graph(X, k, metric)
    idx_k = idx[:, :k]
    r_k = dist[:, k - 1]
    ell, n_zero = log_density(r_k, k, N, d)
    A = label_agreement(y, idx_k)
    region, tau_rho = assign_regions(ell, A, q_rho, tau_A)
    return RegionResult(k, q_rho, tau_A, metric, tau_rho, ell, A, region, idx_k, n_zero)


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #
def region_table(res: RegionResult, y: np.ndarray) -> pd.DataFrame:
    """Counts and % of each region, per class and overall."""
    rows = []
    groups = [("class 0", y == 0), ("class 1", y == 1), ("all", np.ones(len(y), bool))]
    for name, m in groups:
        n = int(m.sum())
        row = {"group": name, "n": n}
        for code, rname in REGION_NAMES.items():
            c = int((res.region[m] == code).sum())
            row[f"{rname}_n"] = c
            row[f"{rname}_%"] = round(100 * c / n, 2) if n else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def stats_table(res: RegionResult) -> pd.DataFrame:
    return pd.DataFrame({"log_density_l": res.ell, "agreement_A": res.A}).describe(
        percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]
    ).T


def plot_regions(res: RegionResult, y: np.ndarray, path: Path, title: str, seed: int = config.SEED) -> None:
    rng = np.random.default_rng(seed)
    jitter = rng.uniform(-0.02, 0.02, size=len(y))  # A takes only k+1 values; jitter for display only
    panels = [("all samples", np.ones(len(y), bool)), ("class 0", y == 0), ("class 1", y == 1)]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), sharex=True, sharey=True)
    for ax, (name, m) in zip(axes, panels):
        for code in (SPARSE, SAFE, AMBIGUOUS):
            mm = m & (res.region == code)
            ax.scatter(res.ell[mm], res.A[mm] + jitter[mm], s=7, alpha=0.5, linewidths=0,
                       color=REGION_COLORS[code], label=f"{REGION_NAMES[code]} ({int(mm.sum())})")
        ax.axvline(res.tau_rho, color="k", ls="--", lw=1)
        ax.axhline(res.tau_A, color="k", ls=":", lw=1)
        ax.set_title(f"{name} (n={int(m.sum())})")
        ax.set_xlabel(r"log-density $\ell_i$")
        ax.legend(loc="lower left", fontsize=8, markerscale=2)
    axes[0].set_ylabel(r"label agreement $A_i$ (jittered)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def inspect_samples(
    texts: list[str], y: np.ndarray, uids: np.ndarray, res: RegionResult, n: int = 30,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Texts to read by eye: most conflicting, borderline and random AMBIGUOUS, plus a few SAFE."""
    rng = np.random.default_rng(seed)
    amb = np.flatnonzero(res.region == AMBIGUOUS)
    safe = np.flatnonzero(res.region == SAFE)
    groups: dict[str, np.ndarray] = {}
    if len(amb):
        groups["most_conflicting"] = amb[np.lexsort((-res.ell[amb], res.A[amb]))][:n]   # lowest A first
        groups["borderline"] = amb[np.lexsort((-res.ell[amb], -res.A[amb]))][:n]        # A just below tau_A
        groups["random_ambiguous"] = rng.choice(amb, size=min(n, len(amb)), replace=False)
    if len(safe):
        groups["random_safe"] = rng.choice(safe, size=min(max(n // 3, 5), len(safe)), replace=False)
    rows = []
    for g, ids in groups.items():
        for i in ids:
            j = int(res.idx_k[i, 0])
            rows.append({
                "group": g, "uid": int(uids[i]), "label": int(y[i]),
                "region": REGION_NAMES[int(res.region[i])],
                "agreement_A": round(float(res.A[i]), 3), "log_density_l": round(float(res.ell[i]), 2),
                "nn1_label": int(y[j]), "nn1_text": texts[j][:200], "text": texts[i][:400],
            })
    return pd.DataFrame(rows)


def run_sweep(
    X: np.ndarray, y: np.ndarray, ks=(5, 10, 15, 20, 30), q_rhos=(0.1, 0.2, 0.3),
    tau_As=(0.4, 0.5, 0.6), metric: str = "euclidean",
) -> pd.DataFrame:
    """Region percentages over a (k, q_rho, tau_A) grid; one kNN search reused for all k."""
    graph = knn_graph(X, max(ks), metric)
    rows = []
    for k, q, t in itertools.product(ks, q_rhos, tau_As):
        res = estimate_regions(X, y, k, q, t, metric, graph=graph)
        row = {"k": k, "q_rho": q, "tau_A": t}
        for code, name in REGION_NAMES.items():
            row[f"{name}_%"] = round(100 * float((res.region == code).mean()), 2)
        for c in (0, 1):
            m = y == c
            row[f"AMBIGUOUS_%_class{c}"] = round(100 * float((res.region[m] == AMBIGUOUS).mean()), 2)
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def analyse(
    dataset: str, split: str, k: int, q_rho: float, tau_A: float, metric: str,
    model: str, max_length: int, n_samples: int, sweep: bool,
    device: str = config.DEVICE, batch_size: int = config.BATCH_SIZE,
) -> RegionResult:
    import embeddings
    import prepare_data

    splits = prepare_data.get_splits(dataset)
    df = splits[split]
    X = embeddings.embed_texts(df["text"].tolist(), tag=f"{dataset}_{split}",
                               model_name=model, max_length=max_length,
                               device=device, batch_size=batch_size)
    y = df["label"].to_numpy()
    N, d = X.shape
    print(f"\n=== Regions on {dataset}/{split}: N={N}, d={d}, k={k}, q_rho={q_rho}, "
          f"tau_A={tau_A}, metric={metric} ===")

    res = estimate_regions(X, y, k, q_rho, tau_A, metric)
    out = config.ANALYSIS_DIR / f"{dataset}_{split}_k{k}_q{q_rho}_tauA{tau_A}_{metric}"
    out.mkdir(parents=True, exist_ok=True)

    table = region_table(res, y)
    stats = stats_table(res)
    print(f"\ntau_rho (quantile {q_rho} of l) = {res.tau_rho:.3f}")
    if res.n_zero_radius:
        print(f"WARNING: {res.n_zero_radius} samples have r_k = 0 (identical embeddings); "
              f"their density is capped by eps={EPS}.")
    print("\nRegions per class:")
    print(table.to_string(index=False))
    print("\nSummary statistics:")
    print(stats.round(3).to_string())

    table.to_csv(out / "region_counts.csv", index=False)
    stats.to_csv(out / "summary_stats.csv")
    pd.DataFrame({"uid": df["uid"], "label": y, "log_density": res.ell, "agreement": res.A,
                  "region": [REGION_NAMES[int(r)] for r in res.region]}
                 ).to_csv(out / "regions_per_sample.csv", index=False)
    (out / "params.json").write_text(json.dumps({
        "dataset": dataset, "split": split, "N": N, "d": d, "k": k, "q_rho": q_rho, "tau_A": tau_A,
        "metric": metric, "tau_rho": res.tau_rho, "model": model, "max_length": max_length,
        "seed": config.SEED, "n_zero_radius": res.n_zero_radius}, indent=2), encoding="utf-8")

    plot_regions(res, y, out / "scatter_density_vs_agreement.png",
                 f"{dataset}/{split}: k={k}, q_rho={q_rho}, tau_A={tau_A}")
    samples = inspect_samples(df["text"].tolist(), y, df["uid"].to_numpy(), res, n=n_samples)
    samples.to_csv(out / "ambiguous_samples.csv", index=False, encoding="utf-8-sig")

    print("\nRandom AMBIGUOUS examples (text -> nearest neighbour):")
    for _, r in samples[samples["group"] == "random_ambiguous"].head(5).iterrows():
        print(f"  [y={r['label']}, A={r['agreement_A']}] {r['text'][:140]}")
        print(f"     nn1 [y={r['nn1_label']}] {r['nn1_text'][:140]}")
    print(f"\nOutputs written to {out}")

    if sweep:
        sw = run_sweep(X, y, metric=metric)
        sw.to_csv(out / "sensitivity_sweep.csv", index=False)
        print("\nSensitivity sweep (first rows):")
        print(sw.head(12).to_string(index=False))
        print(f"Full sweep: {out / 'sensitivity_sweep.csv'}")
    return res


def main() -> None:
    config.fix_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dataset", choices=["twitter", "reddit"], default="twitter")
    ap.add_argument("--split", choices=["train", "val", "test"], default="train")
    ap.add_argument("--k", type=int, default=config.K)
    ap.add_argument("--q-rho", type=float, default=config.Q_RHO)
    ap.add_argument("--tau-a", type=float, default=config.TAU_A)
    ap.add_argument("--metric", choices=["euclidean", "cosine"], default="euclidean")
    ap.add_argument("--model", default=config.EMBED_MODEL)
    ap.add_argument("--max-length", type=int, default=config.MAX_LENGTH)
    ap.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda", "directml"], default=config.DEVICE)
    ap.add_argument("--n-samples", type=int, default=30)
    ap.add_argument("--sweep", action="store_true", help="also run the (k, q_rho, tau_A) sensitivity grid")
    a = ap.parse_args()
    config.ensure_dirs()
    analyse(a.dataset, a.split, a.k, a.q_rho, a.tau_a, a.metric, a.model, a.max_length,
            a.n_samples, a.sweep, device=a.device, batch_size=a.batch_size)


if __name__ == "__main__":
    main()