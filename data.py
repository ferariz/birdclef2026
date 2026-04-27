"""
src/data.py
-----------
Audio loading, windowing, and label parsing for BirdCLEF+ 2026.

Design principles:
  - No global state; everything is passed explicitly.
  - Functions are small and testable in isolation.
  - Docstrings include the 'why', not just the 'what'.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import soundfile as sf

# ── Constants ─────────────────────────────────────────────────────────────────

SR             = 32_000          # Competition audio sample rate
WINDOW_SEC     = 5               # Evaluation window size (seconds)
WINDOW_SAMPLES = SR * WINDOW_SEC
FILE_SEC       = 60              # Soundscape duration (seconds)
FILE_SAMPLES   = SR * FILE_SEC
N_WINDOWS      = FILE_SEC // WINDOW_SEC   # 12 windows per file

# Regex for BC2026 soundscape filenames
# e.g. BC2026_Train_0001_S05_20250227_010002.ogg
_FNAME_RE = re.compile(
    r"BC2026_(?:Train|Test)_(\d+)_(S\d+)_(\d{8})_(\d{6})\.ogg"
)

# ── Label utilities ────────────────────────────────────────────────────────────

def build_label_index(sample_submission: pd.DataFrame) -> tuple[list[str], dict[str, int]]:
    """
    Extract the ordered list of species labels from the sample submission header.

    Returns
    -------
    primary_labels : list of str
        All 234 species codes, in submission column order.
    label_to_idx : dict
        Reverse mapping for fast lookup.
    """
    primary_labels = sample_submission.columns[1:].tolist()
    label_to_idx   = {c: i for i, c in enumerate(primary_labels)}
    return primary_labels, label_to_idx


def union_labels(series: pd.Series) -> list[str]:
    """
    Merge semicolon-separated label strings from multiple rows into a sorted
    unique list.  Used when grouping soundscape annotation segments.
    """
    out: set[str] = set()
    for x in series:
        if pd.notna(x):
            for token in str(x).split(";"):
                token = token.strip()
                if token:
                    out.add(token)
    return sorted(out)


def parse_soundscape_labels(
    soundscape_labels: pd.DataFrame,
    label_to_idx: dict[str, int],
    n_classes: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Convert the raw train_soundscapes_labels.csv into:
      - a metadata DataFrame with one row per 5-second window
      - a binary label matrix Y of shape (n_windows, n_classes)

    The competition provides per-window annotations; we group by
    (filename, start, end) to union any multi-label entries, then build
    the binary matrix.

    Parameters
    ----------
    soundscape_labels : DataFrame
        Raw CSV with columns [filename, start, end, primary_label].
    label_to_idx : dict
        Maps species code → column index.
    n_classes : int
        Total number of species (234 for BirdCLEF+ 2026).

    Returns
    -------
    sc : DataFrame
        Columns: filename, start, end, end_sec, row_id, site, hour_utc,
                 label_list, fully_labeled.
    Y : ndarray of uint8, shape (len(sc), n_classes)
    """
    sc = (
        soundscape_labels
        .groupby(["filename", "start", "end"])["primary_label"]
        .apply(union_labels)
        .reset_index(name="label_list")
    )

    sc["end_sec"] = pd.to_timedelta(sc["end"]).dt.total_seconds().astype(int)
    sc["row_id"]  = (
        sc["filename"].str.replace(".ogg", "", regex=False)
        + "_"
        + sc["end_sec"].astype(str)
    )

    # Parse site and hour from filename
    meta = sc["filename"].apply(_parse_fname).apply(pd.Series)
    sc   = pd.concat([sc, meta], axis=1)

    # Mark files that have all 12 windows labeled (used for CV)
    windows_per_file = sc.groupby("filename").size()
    full_files       = set(windows_per_file[windows_per_file == N_WINDOWS].index)
    sc["fully_labeled"] = sc["filename"].isin(full_files)

    # Build binary label matrix
    Y = np.zeros((len(sc), n_classes), dtype=np.uint8)
    for i, lbls in enumerate(sc["label_list"]):
        for lbl in lbls:
            if lbl in label_to_idx:
                Y[i, label_to_idx[lbl]] = 1

    return sc.reset_index(drop=True), Y


# ── Filename parsing ───────────────────────────────────────────────────────────

def _parse_fname(name: str) -> dict:
    """
    Extract site code and UTC hour from a BC2026 soundscape filename.
    Returns {'site': 'unknown', 'hour_utc': -1} for non-matching names.
    """
    m = _FNAME_RE.match(name)
    if not m:
        return {"site": "unknown", "hour_utc": -1}
    _, site, _, hms = m.groups()
    return {"site": site, "hour_utc": int(hms[:2])}


# ── Audio I/O ──────────────────────────────────────────────────────────────────

def read_60s(path: Path | str) -> np.ndarray:
    """
    Load exactly 60 seconds of mono audio at 32 kHz.

    If the file is shorter than expected (common in noisy field recordings),
    we zero-pad to exactly FILE_SAMPLES rather than cropping or skipping,
    so all downstream code can assume a fixed shape.

    Returns
    -------
    y : float32 ndarray of shape (FILE_SAMPLES,)
    """
    y, _sr = sf.read(str(path), dtype="float32", always_2d=False)
    if y.ndim == 2:
        y = y.mean(axis=1)          # stereo → mono
    if len(y) < FILE_SAMPLES:
        y = np.pad(y, (0, FILE_SAMPLES - len(y)))
    else:
        y = y[:FILE_SAMPLES]
    return y


def audio_to_windows(y: np.ndarray) -> np.ndarray:
    """
    Reshape a 60-second audio array into 12 non-overlapping 5-second windows.

    Returns
    -------
    windows : float32 ndarray of shape (N_WINDOWS, WINDOW_SAMPLES)
    """
    return y.reshape(N_WINDOWS, WINDOW_SAMPLES)


# ── CV split helpers ───────────────────────────────────────────────────────────

def get_fully_labeled_subset(
    sc: pd.DataFrame, Y: np.ndarray
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Return only the rows (windows) belonging to fully-labeled soundscapes.

    We use fully-labeled files for CV because partial files would give
    misleadingly low recall (unlabeled windows look like true negatives).
    """
    mask    = sc["fully_labeled"].to_numpy()
    sc_full = sc[mask].reset_index(drop=True)
    Y_full  = Y[mask]
    return sc_full, Y_full
