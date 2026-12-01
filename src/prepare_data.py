"""Dataset inspection, cleaning and leak-free stratified splitting.

Usage (from F:\\nouha, venv active):
    python src\\prepare_data.py --dataset twitter
    python src\\prepare_data.py --dataset reddit --scan-only   # per-folder summary + examples
    python src\\prepare_data.py --dataset both

Cleaning order (identical for both datasets) and what each step removes is logged:
  1. rows with a missing text or label
  2. whitespace normalisation; texts shorter than MIN_CHARS characters
  3. every copy of a text that appears with contradictory labels
  4. exact duplicate texts (case-insensitive, whitespace-normalised), first copy kept
The split is stratified on the label with a fixed seed, and is checked to be
disjoint on both row id and normalised text, so no duplicate can sit in two splits.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config

_WS = re.compile(r"\s+")


def normalize_text(s) -> str:
    return _WS.sub(" ", str(s)).strip()


# --------------------------------------------------------------------------- #
# Generic cleaning + splitting
# --------------------------------------------------------------------------- #
def clean_dataframe(
    df: pd.DataFrame, text_col: str, label_col: str, min_chars: int = config.MIN_CHARS
) -> tuple[pd.DataFrame, dict]:
    """Return (clean_df, log). clean_df has columns uid, text, label, key (+ originals)."""
    log: dict = {"rows_in": int(len(df))}
    d = df.copy()

    keep = d[text_col].notna() & d[label_col].notna()
    log["dropped_missing"] = int((~keep).sum())
    d = d[keep]

    d["text"] = d[text_col].map(normalize_text)
    d["label"] = d[label_col].astype(int)
    d["key"] = d["text"].str.lower()

    n = len(d)
    d = d[d["text"].str.len() >= min_chars]
    log["dropped_short"] = int(n - len(d))

    n_labels = d.groupby("key")["label"].transform("nunique")
    conflict = n_labels > 1
    log["texts_with_conflicting_labels"] = int(d.loc[conflict, "key"].nunique())
    log["dropped_conflicting_rows"] = int(conflict.sum())
    d = d[~conflict]

    n = len(d)
    d = d.drop_duplicates("key", keep="first")
    log["dropped_duplicates"] = int(n - len(d))

    d = d.reset_index(drop=True)
    d.insert(0, "uid", np.arange(len(d)))
    log["rows_out"] = int(len(d))
    log["label_counts"] = {int(k): int(v) for k, v in d["label"].value_counts().sort_index().items()}
    return d, log


def stratified_split(
    df: pd.DataFrame,
    val_frac: float = config.VAL_FRAC,
    test_frac: float = config.TEST_FRAC,
    seed: int = config.SEED,
) -> dict[str, pd.DataFrame]:
    """Stratified train/val/test split with a fixed seed and leakage checks."""
    trainval, test = train_test_split(
        df, test_size=test_frac, stratify=df["label"], random_state=seed
    )
    train, val = train_test_split(
        trainval,
        test_size=val_frac / (1.0 - test_frac),
        stratify=trainval["label"],
        random_state=seed,
    )
    out = {
        name: part.sort_values("uid").reset_index(drop=True)
        for name, part in (("train", train), ("val", val), ("test", test))
    }
    names = list(out)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = out[names[i]], out[names[j]]
            assert not set(a["uid"]) & set(b["uid"]), f"uid overlap {names[i]}/{names[j]}"
            assert not set(a["key"]) & set(b["key"]), f"text overlap {names[i]}/{names[j]}"
    return out


def save_splits(dataset: str, splits: dict[str, pd.DataFrame], log: dict) -> None:
    config.ensure_dirs()
    for name, part in splits.items():
        part.to_csv(config.PROCESSED_DIR / f"{dataset}_{name}.csv", index=False, encoding="utf-8")
    meta = {
        "dataset": dataset,
        "seed": config.SEED,
        "cleaning": log,
        "split_sizes": {k: int(len(v)) for k, v in splits.items()},
        "split_label_counts": {
            k: {int(l): int(c) for l, c in v["label"].value_counts().sort_index().items()}
            for k, v in splits.items()
        },
    }
    (config.PROCESSED_DIR / f"{dataset}_split_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )


def print_splits(splits: dict[str, pd.DataFrame]) -> None:
    print("\nSplit summary (stratified, seed =", config.SEED, ")")
    print(f"{'split':<6} {'n':>6} {'class 0':>8} {'class 1':>8} {'% class 1':>10}")
    for name, p in splits.items():
        c1 = int((p["label"] == 1).sum())
        print(f"{name:<6} {len(p):>6} {len(p) - c1:>8} {c1:>8} {100 * c1 / len(p):>9.1f}%")


def print_cleaning_log(log: dict) -> None:
    print("\nCleaning log")
    for k, v in log.items():
        print(f"  {k:<32} {v}")


# --------------------------------------------------------------------------- #
# Twitter
# --------------------------------------------------------------------------- #
def inspect_twitter(df: pd.DataFrame, text_col: str = "tweet", label_col: str = "intention") -> dict:
    key = df[text_col].astype(str).map(lambda s: normalize_text(s).lower())
    lab_per_text = df.assign(_k=key).groupby("_k")[label_col].nunique()
    lens = df[text_col].astype(str).str.len()
    report = {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "missing_per_column": {c: int(v) for c, v in df.isna().sum().items()},
        "label_counts": {int(k): int(v) for k, v in df[label_col].value_counts().sort_index().items()},
        "duplicate_texts_raw (extra copies)": int(df.duplicated(subset=[text_col]).sum()),
        "duplicate_texts_normalised (extra copies)": int(key.duplicated().sum()),
        "exact_duplicate_rows (text+label)": int(df.duplicated().sum()),
        "texts_with_conflicting_labels": int((lab_per_text > 1).sum()),
        f"texts_shorter_than_{config.MIN_CHARS}_chars": int(
            (df[text_col].astype(str).map(lambda s: len(normalize_text(s))) < config.MIN_CHARS).sum()
        ),
        "char_length_median": float(lens.median()),
        "char_length_max": int(lens.max()),
    }
    return report


def load_twitter_raw(path: Path = config.TWITTER_CSV) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Twitter CSV not found: {path}")
    return pd.read_csv(path, encoding="utf-8")


def prepare_twitter(save: bool = True) -> dict[str, pd.DataFrame]:
    raw = load_twitter_raw()
    print(f"\n=== Suicide_Twitter: {config.TWITTER_CSV} ===")
    for k, v in inspect_twitter(raw).items():
        print(f"  {k:<44} {v}")
    clean, log = clean_dataframe(raw, "tweet", "intention")
    print_cleaning_log(log)
    splits = stratified_split(clean)
    print_splits(splits)
    if save:
        save_splits("twitter", splits, log)
        print(f"\nSaved splits to {config.PROCESSED_DIR}")
    return splits


# --------------------------------------------------------------------------- #
# Reddit  (one .txt per user, folder = class)
# --------------------------------------------------------------------------- #
def _read_user_file(p: Path) -> list[str]:
    raw = p.read_text(encoding="utf-8", errors="replace")
    return [ln.strip() for ln in raw.splitlines() if ln.strip()]


def scan_reddit(root: Path | None = None) -> None:
    """Summarise each class folder: file counts, sizes, lines per file, and a few examples."""
    root = root or config.find_reddit_root()
    print(f"\n=== Depression_Reddit scan: {root} ===")
    for folder, label in config.REDDIT_CLASS_DIRS.items():
        d = root / folder
        files = sorted(d.glob("*.txt"))
        if not files:
            print(f"\n{folder}: NO .txt files")
            continue
        sizes = np.array([f.stat().st_size for f in files])
        lines = [_read_user_file(f) for f in files]
        nl = np.array([len(x) for x in lines])
        other = [q.name for q in d.iterdir() if q.is_file() and q.suffix.lower() != ".txt"]
        print(f"\n{folder}  (label {label}): {len(files)} .txt files, {len(other)} other files")
        print(f"  bytes per file        : min {sizes.min()}  median {np.median(sizes):.0f}  "
              f"p90 {np.percentile(sizes, 90):.0f}  max {sizes.max()}")
        print(f"  non-empty lines/file  : min {nl.min()}  median {np.median(nl):.0f}  max {nl.max()}")
        print(f"  empty files: {(nl == 0).sum()}   1-line files: {(nl == 1).sum()}   "
              f">1-line files: {(nl > 1).sum()}")
        order = np.argsort(sizes)
        for tag, i in (("median-size", order[len(order) // 2]), ("largest", order[-1])):
            print(f"  example ({tag}, {sizes[i]} bytes, {nl[i]} lines), first 3 lines:")
            for ln in lines[i][:3]:
                print(f"    | {ln[:160]}")
    print(f"\nExcluded by name: {sorted(config.REDDIT_EXCLUDE_FILES)}   unit: {config.REDDIT_UNIT!r}")


def load_reddit(unit: str = config.REDDIT_UNIT, root: Path | None = None) -> pd.DataFrame:
    """Columns: _text_src, _label_src (1 = depression), user, source_file."""
    if unit not in ("file", "line"):
        raise ValueError("unit must be 'file' or 'line'")
    root = root or config.find_reddit_root()
    rows, skipped = [], []
    for folder, label in config.REDDIT_CLASS_DIRS.items():
        for f in sorted((root / folder).glob("*.txt")):
            if f.name.lower() in {n.lower() for n in config.REDDIT_EXCLUDE_FILES}:
                skipped.append(f"{folder}/{f.name}")
                continue
            lines = _read_user_file(f)
            if not lines:
                continue
            texts = [" ".join(lines)] if unit == "file" else lines
            for t in texts:
                rows.append({"_text_src": t, "_label_src": label, "user": f.stem,
                             "source_file": f"{folder}/{f.name}"})
    df = pd.DataFrame(rows)
    print(f"Reddit loaded (unit={unit!r}): {len(df)} samples from {df['user'].nunique()} users; "
          f"skipped {skipped}")
    both = df.groupby("user")["_label_src"].nunique()
    both = both[both > 1].index
    if len(both):
        print(f"WARNING: {len(both)} user name(s) occur in both classes; dropping them.")
        df = df[~df["user"].isin(both)]
    return df


def prepare_reddit(unit: str = config.REDDIT_UNIT, save: bool = True) -> dict[str, pd.DataFrame]:
    raw = load_reddit(unit)
    clean, log = clean_dataframe(raw, "_text_src", "_label_src")
    print_cleaning_log(log)
    if clean["label"].nunique() != 2:
        raise RuntimeError(f"Expected 2 classes, got {sorted(clean['label'].unique())}")

    # Split by USER (stratified on the user's class): no user ever appears in two splits.
    users = clean.drop_duplicates("user")[["user", "label"]].reset_index(drop=True)
    users["uid"] = np.arange(len(users))
    users["key"] = users["user"].str.lower()
    user_split = stratified_split(users)
    splits = {
        name: clean[clean["user"].isin(set(u["user"]))].sort_values("uid").reset_index(drop=True)
        for name, u in user_split.items()
    }
    names = list(splits)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not set(splits[names[i]]["user"]) & set(splits[names[j]]["user"]), "user leakage"
            assert not set(splits[names[i]]["key"]) & set(splits[names[j]]["key"]), "text leakage"
    print_splits(splits)
    print("Users per split:", {k: int(v["user"].nunique()) for k, v in splits.items()})
    if save:
        save_splits(f"reddit_{unit}", splits, log)
        print(f"\nSaved splits to {config.PROCESSED_DIR}")
    return splits


# --------------------------------------------------------------------------- #
def get_splits(dataset: str) -> dict[str, pd.DataFrame]:
    if dataset == "twitter":
        return prepare_twitter()
    if dataset == "reddit":
        return prepare_reddit()
    raise ValueError(f"unknown dataset {dataset!r}")


def main() -> None:
    config.fix_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dataset", choices=["twitter", "reddit", "both"], default="both")
    ap.add_argument("--scan-only", action="store_true", help="only print the Reddit folder scan")
    ap.add_argument("--reddit-unit", choices=["file", "line"], default=config.REDDIT_UNIT)
    args = ap.parse_args()

    if args.scan_only:
        scan_reddit()
        return
    if args.dataset in ("twitter", "both"):
        prepare_twitter()
    if args.dataset in ("reddit", "both"):
        try:
            prepare_reddit(args.reddit_unit)
        except Exception as e:  # noqa: BLE001
            print(f"\n[Reddit not prepared] {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
