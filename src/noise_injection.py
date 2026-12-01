"""Synthetic label noise on the TRAIN labels only, plus region diagnostics.

Modes
  symmetric   exactly round(eta*N) training labels are flipped, chosen uniformly.
  asymmetric  class-conditional: class 0 -> 1 at rate eta, class 1 -> 0 at rate
              eta * asym_ratio (default 0.5). Rates are applied per class, exactly.
  region      the PDF protocol ("noise concentrated in ambiguous regions"): regions
              are estimated on the CLEAN train labels and flips are drawn with
              probability proportional to a weight per region (default AMBIGUOUS 8,
              SPARSE 2, SAFE 1 -- these weights are my assumption, confirm with Sihem).
              AMBIGUOUS is only ~5-9% of the data, so at large eta the flips spill into
              the other regions.

Validation and test labels are never touched: only y_train goes through this module.
Every function returns (y_noisy, is_corrupted) with is_corrupted = (y_noisy != y_clean).
The random stream depends on (seed, mode, eta), so runs are reproducible and different
eta values are independent draws.

Region diagnostic: regions are re-estimated on the NOISY labels (this is what the method
sees). Note that a flipped label disagrees with its clean neighbours by construction, so
corrupted samples landing in AMBIGUOUS shows the noise is detectable, not that real label
noise behaves this way. SPARSE depends only on density, not on labels, so uniform noise
cannot be enriched there.

Usage (from F:\\nouha, venv active):
    python src\\noise_injection.py --dataset twitter --mode symmetric
    python src\\noise_injection.py --dataset twitter --mode asymmetric --asym-ratio 0.5
    python src\\noise_injection.py --dataset reddit --mode region --eta 0.1 0.2
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import ambiguous_regions as ar
import config

NOISY_DIR = config.PROCESSED_DIR / "noisy"
NOISE_RESULTS_DIR = config.RESULTS_DIR / "noise"
MODES = ("symmetric", "asymmetric", "region")
_MODE_CODE = {"symmetric": 1, "asymmetric": 2, "region": 3}
DEFAULT_REGION_WEIGHTS = {"AMBIGUOUS": 8.0, "SPARSE": 2.0, "SAFE": 1.0}


# --------------------------------------------------------------------------- #
# Data loading shared with baseline_classifier.py
# --------------------------------------------------------------------------- #
def load_dataset(dataset: str) -> dict[str, dict]:
    """Splits from prepare_data + cached embeddings. Row order matches each split."""
    import embeddings
    import prepare_data

    splits = prepare_data.get_splits(dataset)
    out = {}
    for name, df in splits.items():
        X = embeddings.embed_texts(df["text"].tolist(), tag=f"{dataset}_{name}")
        assert X.shape[0] == len(df), f"{dataset}/{name}: {X.shape[0]} embeddings vs {len(df)} rows"
        out[name] = {"X": X, "y": df["label"].to_numpy().astype(int),
                     "uid": df["uid"].to_numpy(), "texts": df["text"].tolist()}
    return out


# --------------------------------------------------------------------------- #
# Injectors
# --------------------------------------------------------------------------- #
def _rng(seed: int, mode: str, eta: float) -> np.random.Generator:
    return np.random.default_rng([int(seed), int(round(eta * 1000)), _MODE_CODE[mode]])


def _check_binary(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y).astype(int)
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError(f"labels must be 0/1, got {np.unique(y)}")
    return y


def _flip(y: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_noisy = y.copy()
    y_noisy[idx] = 1 - y_noisy[idx]
    return y_noisy, y_noisy != y


def inject_symmetric(y_clean, eta: float, seed: int = config.SEED):
    y = _check_binary(y_clean)
    rng = _rng(seed, "symmetric", eta)
    idx = rng.choice(len(y), size=int(round(eta * len(y))), replace=False)
    return _flip(y, idx)


def inject_asymmetric(y_clean, rate_01: float, rate_10: float, seed: int = config.SEED):
    """rate_01: share of class-0 samples flipped to 1; rate_10: share of class-1 flipped to 0."""
    y = _check_binary(y_clean)
    rng = np.random.default_rng([int(seed), int(round(rate_01 * 1000)), int(round(rate_10 * 1000)), 2])
    idx = []
    for cls, rate in ((0, rate_01), (1, rate_10)):
        members = np.flatnonzero(y == cls)
        idx.append(rng.choice(members, size=int(round(rate * len(members))), replace=False))
    return _flip(y, np.concatenate(idx))


def inject_region(y_clean, region: np.ndarray, eta: float, weights=None, seed: int = config.SEED):
    """Flip round(eta*N) labels, drawn with probability proportional to the region weight."""
    y = _check_binary(y_clean)
    weights = weights or DEFAULT_REGION_WEIGHTS
    w = np.array([weights[ar.REGION_NAMES[int(r)]] for r in region], dtype=float)
    rng = _rng(seed, "region", eta)
    idx = rng.choice(len(y), size=int(round(eta * len(y))), replace=False, p=w / w.sum())
    return _flip(y, idx)


def make_noisy_labels(
    y_clean, X_train, mode: str, eta: float, seed: int = config.SEED,
    asym_ratio: float = 0.5, region_weights=None,
    k: int = config.K, q_rho: float = config.Q_RHO, tau_A: float = config.TAU_A,
):
    """Dispatch on mode. Returns (y_noisy, is_corrupted)."""
    if mode == "symmetric":
        return inject_symmetric(y_clean, eta, seed)
    if mode == "asymmetric":
        return inject_asymmetric(y_clean, eta, eta * asym_ratio, seed)
    if mode == "region":
        clean_regions = ar.estimate_regions(X_train, _check_binary(y_clean), k, q_rho, tau_A).region
        return inject_region(y_clean, clean_regions, eta, region_weights, seed)
    raise ValueError(f"mode must be one of {MODES}")


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #
def region_diagnostics(X, y_noisy, is_corrupted, k=config.K, q_rho=config.Q_RHO,
                       tau_A=config.TAU_A, metric="euclidean"):
    """Regions on the NOISY labels. Returns (RegionResult, share_table, rate_table)."""
    res = ar.estimate_regions(X, y_noisy, k, q_rho, tau_A, metric)
    N, n_cor = len(y_noisy), int(is_corrupted.sum())
    overall = n_cor / N if N else float("nan")

    share_rows = []
    for name, m in (("corrupted", is_corrupted), ("clean", ~is_corrupted), ("all", np.ones(N, bool))):
        n = int(m.sum())
        row = {"group": name, "n": n}
        for code, rname in ar.REGION_NAMES.items():
            c = int((res.region[m] == code).sum())
            row[f"{rname}_n"] = c
            row[f"{rname}_%"] = round(100 * c / n, 2) if n else float("nan")
        share_rows.append(row)

    sets = {rname: res.region == code for code, rname in ar.REGION_NAMES.items()}
    sets["AMBIGUOUS+SPARSE"] = res.region != ar.SAFE
    rate_rows = []
    for name, m in sets.items():
        n, c = int(m.sum()), int((m & is_corrupted).sum())
        rate_rows.append({
            "region": name, "n": n, "n_corrupted": c,
            "noise_rate_%": round(100 * c / n, 2) if n else float("nan"),
            "lift_vs_overall": round((c / n) / overall, 2) if n and overall > 0 else float("nan"),
            "share_of_all_corrupted_%": round(100 * c / n_cor, 2) if n_cor else float("nan"),
        })
    return res, pd.DataFrame(share_rows), pd.DataFrame(rate_rows)


def parse_region_weights(s: str | None):
    if not s:
        return None
    a, sp, sf = (float(x) for x in s.split(","))
    return {"AMBIGUOUS": a, "SPARSE": sp, "SAFE": sf}


def run(dataset: str, mode: str, etas, seed: int, asym_ratio: float, region_weights,
        k: int, q_rho: float, tau_A: float, save: bool = True) -> pd.DataFrame:
    data = load_dataset(dataset)
    X, y, uid = data["train"]["X"], data["train"]["y"], data["train"]["uid"]
    print(f"\n{dataset}/train: N={len(y)}, class-1 share={y.mean():.3f}; "
          f"val/test ({len(data['val']['y'])}/{len(data['test']['y'])}) stay clean.")

    clean_res = ar.estimate_regions(X, y, k, q_rho, tau_A)
    print("Regions on CLEAN train labels: " + "  ".join(
        f"{n}={100 * (clean_res.region == c).mean():.2f}%" for c, n in ar.REGION_NAMES.items()))

    NOISE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    NOISY_DIR.mkdir(parents=True, exist_ok=True)
    all_rates, all_shares = [], []
    for eta in etas:
        y_noisy, is_cor = make_noisy_labels(y, X, mode, eta, seed, asym_ratio, region_weights, k, q_rho, tau_A)
        assert np.array_equal(y_noisy != y, is_cor)
        c0, c1 = int(((y == 0) & is_cor).sum()), int(((y == 1) & is_cor).sum())
        print(f"\n=== {mode}, eta={eta}: {int(is_cor.sum())} flipped ({100 * is_cor.mean():.2f}%)"
              f"  [0->1: {c0}, 1->0: {c1}]  class-1 share after noise: {y_noisy.mean():.3f} ===")
        _, shares, rates = region_diagnostics(X, y_noisy, is_cor, k, q_rho, tau_A)
        print("Where do corrupted / clean labels land? (regions estimated on noisy labels)")
        print(shares.to_string(index=False))
        print("Noise rate per region:")
        print(rates.to_string(index=False))
        for df_ in (shares, rates):
            df_.insert(0, "eta", eta)
            df_.insert(0, "mode", mode)
        all_shares.append(shares)
        all_rates.append(rates)
        if save:
            pd.DataFrame({"uid": uid, "label_clean": y, "label_noisy": y_noisy,
                          "is_corrupted": is_cor.astype(int)}).to_csv(
                NOISY_DIR / f"{dataset}_{mode}_eta{eta}_seed{seed}.csv", index=False)

    rates_df, shares_df = pd.concat(all_rates), pd.concat(all_shares)
    if save:
        rates_df.to_csv(NOISE_RESULTS_DIR / f"{dataset}_{mode}_seed{seed}_region_noise_rates.csv", index=False)
        shares_df.to_csv(NOISE_RESULTS_DIR / f"{dataset}_{mode}_seed{seed}_region_shares.csv", index=False)
        (NOISE_RESULTS_DIR / f"{dataset}_{mode}_seed{seed}_params.json").write_text(json.dumps({
            "dataset": dataset, "mode": mode, "etas": list(etas), "seed": seed,
            "asym_ratio": asym_ratio, "region_weights": region_weights or DEFAULT_REGION_WEIGHTS,
            "k": k, "q_rho": q_rho, "tau_A": tau_A, "n_train": int(len(y))}, indent=2), encoding="utf-8")
        print(f"\nNoisy labels -> {NOISY_DIR}\nDiagnostics  -> {NOISE_RESULTS_DIR}")
    return rates_df


def main() -> None:
    config.fix_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dataset", choices=["twitter", "reddit"], default="twitter")
    ap.add_argument("--mode", choices=MODES, default="symmetric")
    ap.add_argument("--eta", type=float, nargs="+", default=[0.10, 0.20, 0.30, 0.40])
    ap.add_argument("--asym-ratio", type=float, default=0.5, help="rate(1->0) = ratio * rate(0->1)")
    ap.add_argument("--region-weights", default=None, help="'AMB,SPARSE,SAFE' e.g. 8,2,1")
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--k", type=int, default=config.K)
    ap.add_argument("--q-rho", type=float, default=config.Q_RHO)
    ap.add_argument("--tau-a", type=float, default=config.TAU_A)
    a = ap.parse_args()
    run(a.dataset, a.mode, a.eta, a.seed, a.asym_ratio, parse_region_weights(a.region_weights),
        a.k, a.q_rho, a.tau_a)


if __name__ == "__main__":
    main()
