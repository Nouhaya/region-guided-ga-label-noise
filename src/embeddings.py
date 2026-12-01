"""L2-normalised Sentence-BERT embeddings with explicit truncation and a disk cache.

Runs on CPU by default when no CUDA GPU exists (nothing is hard-coded to "cuda").
--device auto|cpu|cuda|directml  (directml is opt-in; any failure falls back to CPU)

Usage (from F:\\nouha, venv active):
    python src\\embeddings.py --dataset twitter
    python src\\embeddings.py --dataset twitter --device cpu --batch-size 64 --max-length 128

Embeddings are cached as .npy in F:\\nouha\\cache\\. The cache file name contains the
dataset/split tag, the model, max_length and a hash of the exact texts, so changing
any of them (or the cleaning/split) produces a new file instead of silently reusing
stale vectors.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

import config


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def _hash_texts(texts: list[str]) -> str:
    h = hashlib.sha1()
    for t in texts:
        h.update(t.encode("utf-8", "ignore"))
        h.update(b"\0")
    return h.hexdigest()[:16]


def cache_path(tag: str, model_name: str, max_length: int, texts: list[str]) -> Path:
    name = f"{_slug(tag)}__{_slug(model_name)}__L{max_length}__{_hash_texts(texts)}.npy"
    return config.CACHE_DIR / name


def resolve_device(requested: str = "auto"):
    """Return (device, printable_name). Never assumes CUDA; falls back to CPU."""
    import torch

    req = (requested or "auto").lower()
    if req == "cpu":
        return "cpu", "cpu"
    if req in ("auto", "cuda"):
        if torch.cuda.is_available():
            return "cuda", f"cuda ({torch.cuda.get_device_name(0)})"
        if req == "cuda":
            print("[device] cuda requested but torch.cuda.is_available() is False -> using cpu")
        return "cpu", "cpu"
    if req == "directml":
        try:
            import torch_directml

            return torch_directml.device(), f"directml ({torch_directml.device_name(0)})"
        except Exception as e:  # noqa: BLE001 - any failure -> CPU
            print(f"[device] directml unavailable ({type(e).__name__}: {e}) -> using cpu")
            return "cpu", "cpu"
    raise ValueError(f"unknown device {requested!r}")


def _encode(model, texts, batch_size):
    return model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)


def embed_texts(
    texts,
    tag: str,
    model_name: str = config.EMBED_MODEL,
    max_length: int = config.MAX_LENGTH,
    batch_size: int = config.BATCH_SIZE,
    device: str | None = config.DEVICE,
    force: bool = False,
) -> np.ndarray:
    """Return a float32 array (n, d) of L2-normalised embeddings, computed once and cached."""
    texts = [str(t) for t in texts]
    config.ensure_dirs()
    path = cache_path(tag, model_name, max_length, texts)

    if path.exists() and not force:
        X = np.load(path)
        if X.shape[0] == len(texts):
            print(f"[cache hit] {path.name}  shape={X.shape}")
            return X
        print(f"[cache mismatch] {path.name} has {X.shape[0]} rows, expected {len(texts)}; recomputing")

    import torch
    from sentence_transformers import SentenceTransformer

    dev, dev_name = resolve_device(device or "auto")
    print(f"[device] {dev_name}   torch threads: {torch.get_num_threads()}   batch_size: {batch_size}")
    try:
        model = SentenceTransformer(model_name, device=dev)
    except Exception as e:  # noqa: BLE001
        if dev_name == "cpu":
            raise
        print(f"[device] could not load model on {dev_name} ({type(e).__name__}) -> using cpu")
        dev, dev_name = "cpu", "cpu"
        model = SentenceTransformer(model_name, device="cpu")
    model.max_seq_length = max_length  # explicit truncation: tokens beyond this are cut

    try:  # how many texts actually get truncated
        ids = model.tokenizer(texts, add_special_tokens=True, truncation=False, verbose=False)["input_ids"]
        n_trunc = int(sum(len(i) > max_length for i in ids))
        print(f"[truncation] {n_trunc}/{len(texts)} texts ({100 * n_trunc / max(len(texts), 1):.1f}%) "
              f"exceed {max_length} tokens and are truncated")
    except Exception:  # noqa: BLE001 - purely informational
        n_trunc = None

    t0 = time.time()
    try:
        X = _encode(model, texts, batch_size)
    except Exception as e:  # noqa: BLE001 - e.g. an op unsupported on directml
        if dev_name == "cpu":
            raise
        print(f"[device] encoding failed on {dev_name} ({type(e).__name__}: {e}) -> retrying on cpu")
        dev, dev_name = "cpu", "cpu"
        model = model.to("cpu")
        X = _encode(model, texts, batch_size)
    print(f"[encode] {len(texts)} texts in {time.time() - t0:.1f}s")

    assert np.isfinite(X).all(), "non-finite values in embeddings"
    norms = np.linalg.norm(X, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3), f"embeddings not L2-normalised (min {norms.min():.4f})"

    np.save(path, X)
    path.with_suffix(".json").write_text(
        json.dumps(
            {"tag": tag, "model": model_name, "max_length": max_length, "n": len(texts),
             "dim": int(X.shape[1]), "n_truncated": n_trunc, "device": dev_name},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[saved] {path}")
    return X


def embed_splits(dataset: str, splits: dict, **kwargs) -> dict[str, np.ndarray]:
    """Embed each split's `text` column. Row order matches the split DataFrame."""
    return {
        name: embed_texts(df["text"].tolist(), tag=f"{dataset}_{name}", **kwargs)
        for name, df in splits.items()
    }


def main() -> None:
    config.fix_console()
    import prepare_data

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dataset", choices=["twitter", "reddit"], default="twitter")
    ap.add_argument("--model", default=config.EMBED_MODEL)
    ap.add_argument("--max-length", type=int, default=config.MAX_LENGTH)
    ap.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda", "directml"], default=config.DEVICE)
    ap.add_argument("--force", action="store_true", help="recompute even if cached")
    args = ap.parse_args()

    splits = prepare_data.get_splits(args.dataset)
    embed_splits(args.dataset, splits, model_name=args.model, max_length=args.max_length,
                 batch_size=args.batch_size, device=args.device, force=args.force)


if __name__ == "__main__":
    main()