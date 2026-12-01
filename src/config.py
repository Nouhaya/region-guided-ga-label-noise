"""Shared paths and defaults for the Ambiguous Data stage.

Paths are derived from the location of this file (F:\\nouha\\src\\config.py), so the
project root is F:\\nouha as long as the src folder sits directly inside it.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"
ANALYSIS_DIR = RESULTS_DIR / "ambiguous_analysis"
PROCESSED_DIR = ROOT / "data_processed"

TWITTER_CSV = (
    ROOT / "twitter-suicidal-intention-dataset-master" / "twitter-suicidal_data.csv"
)

# ---- reproducibility -------------------------------------------------------
SEED = 42

# ---- splits ----------------------------------------------------------------
# Proportions taken from the target sizes 6021 / 1212 / 1819 (total 9052).
# The cleaned CSV has fewer rows, so we keep the proportions, not the counts.
VAL_FRAC = 1212 / 9052
TEST_FRAC = 1819 / 9052
MIN_CHARS = 3  # texts shorter than this (after whitespace normalisation) are dropped

# ---- embeddings ------------------------------------------------------------
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAX_LENGTH = 256  # max tokens per text; longer texts are truncated
BATCH_SIZE = 64
# "auto" = CUDA if available else CPU. Other values: "cpu", "cuda", "directml" (opt-in, untested).
# Override without editing: in PowerShell, $env:EMBED_DEVICE = "cpu"
DEVICE = os.environ.get("EMBED_DEVICE", "auto")

# ---- region defaults (PDF: k, q_rho, tau_A) --------------------------------
K = 15
Q_RHO = 0.20
TAU_A = 0.50

# ---- Reddit ------------------------------------------------------------------
# Layout: one .txt file per Reddit user; the folder name gives the class.
REDDIT_CLASS_DIRS = {"reddit_non_depression": 0, "reddit_depression": 1}  # 1 = depression
# "file": one sample per user file (all of the user's lines joined into one text)
# "line": one sample per non-empty line, split by USER so one user never spans two splits.
# Override without editing: in PowerShell, $env:REDDIT_UNIT = "line"
REDDIT_UNIT = os.environ.get("REDDIT_UNIT", "file")
# "[deleted].txt" exists in BOTH folders: it is a pool of many different anonymous users,
# not one person, so it carries no reliable class. It is dropped.
REDDIT_EXCLUDE_FILES = {"[deleted].txt"}


def find_reddit_root() -> Path:
    """Folder holding both reddit_depression and reddit_non_depression.

    Handles the doubled 'Identifying-depression-master\\Identifying-depression-master' nesting.
    """
    base = ROOT / "Identifying-depression-master"
    for cand in (base / "Data_Collector", base / "Identifying-depression-master" / "Data_Collector"):
        if (cand / "reddit_depression").is_dir() and (cand / "reddit_non_depression").is_dir():
            return cand
    if base.is_dir():
        for d in base.rglob("reddit_depression"):
            if d.is_dir() and (d.parent / "reddit_non_depression").is_dir():
                return d.parent
    raise FileNotFoundError(f"reddit_depression / reddit_non_depression not found under {base}")


def ensure_dirs() -> None:
    for d in (CACHE_DIR, RESULTS_DIR, ANALYSIS_DIR, PROCESSED_DIR):
        d.mkdir(parents=True, exist_ok=True)


def fix_console() -> None:
    """Avoid UnicodeEncodeError when printing tweets in a Windows console."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass