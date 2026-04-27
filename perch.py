"""
src/perch.py
------------
Google Perch v2 inference engine for BirdCLEF+ 2026.

Two backends are supported:
  1. ONNX Runtime  — ~150x faster than TF SavedModel on CPU; preferred.
  2. TF SavedModel — fallback if ONNX wheel is not available.

The public API is a single function: run_perch().
Everything else is an implementation detail.
"""

from __future__ import annotations

import concurrent.futures
import gc
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .data import (
    FILE_SAMPLES,
    N_WINDOWS,
    WINDOW_SAMPLES,
    read_60s,
    _parse_fname,
)

# ── Backend detection ──────────────────────────────────────────────────────────

def _try_load_onnx(onnx_path: Optional[Path]) -> tuple[bool, object]:
    """
    Attempt to load ONNX Runtime and the Perch ONNX model.
    Returns (success, session_or_None).
    """
    if onnx_path is None or not Path(onnx_path).exists():
        return False, None
    try:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )
        return True, session
    except ImportError:
        return False, None


def _load_tf_model(model_dir: Path) -> object:
    """Load Perch as a TF2 SavedModel and return the serving signature."""
    import tensorflow as tf
    tf.experimental.numpy.experimental_enable_numpy_behavior()
    try:
        tf.config.set_visible_devices([], "GPU")
    except Exception:
        pass
    model   = tf.saved_model.load(str(model_dir))
    infer   = model.signatures["serving_default"]
    return infer


# ── Species → Perch index mapping ─────────────────────────────────────────────

def build_species_mapping(
    taxonomy: pd.DataFrame,
    primary_labels: list[str],
    model_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, list[int]]]:
    """
    Map competition species to Perch output indices.

    Perch was trained on a broader vocabulary; many competition species
    have a direct match, others only have genus-level matches, and some
    have no match at all.

    Returns
    -------
    BC_INDICES    : int32 ndarray (n_classes,)
        Perch logit index for each species; NO_LABEL sentinel if unmapped.
    MAPPED_MASK   : bool ndarray (n_classes,)
        True where a direct mapping exists.
    MAPPED_POS    : int32 ndarray
        Positions in PRIMARY_LABELS with a direct mapping.
    MAPPED_BC_IDX : int32 ndarray
        Corresponding Perch indices for MAPPED_POS.
    proxy_map     : dict {label_idx: [bc_indices]}
        Genus-level fallback for unmapped species (Aves, Amphibia, Insecta).
    """
    import re as _re

    bc_labels = (
        pd.read_csv(model_dir / "assets" / "labels.csv")
        .reset_index()
        .rename(columns={"index": "bc_index", "inat2024_fsd50k": "scientific_name"})
    )
    NO_LABEL = len(bc_labels)

    mapping = taxonomy.merge(
        bc_labels.rename(columns={"scientific_name": "scientific_name"}),
        on="scientific_name",
        how="left",
    )
    mapping["bc_index"] = mapping["bc_index"].fillna(NO_LABEL).astype(int)
    lbl2bc = mapping.set_index("primary_label")["bc_index"]

    BC_INDICES  = np.array([int(lbl2bc.loc[c]) for c in primary_labels], dtype=np.int32)
    MAPPED_MASK = BC_INDICES != NO_LABEL
    MAPPED_POS  = np.where(MAPPED_MASK)[0].astype(np.int32)
    MAPPED_BC   = BC_INDICES[MAPPED_MASK].astype(np.int32)

    # ── Genus proxy for unmapped species ──────────────────────────────────────
    label_to_idx   = {c: i for i, c in enumerate(primary_labels)}
    class_name_map = taxonomy.set_index("primary_label")["class_name"].to_dict()
    PROXY_TAXA     = {"Amphibia", "Insecta", "Aves"}

    unmapped_labels = [primary_labels[i] for i in np.where(~MAPPED_MASK)[0]]
    unmapped_df     = taxonomy[taxonomy["primary_label"].isin(unmapped_labels)].copy()

    proxy_map: dict[int, list[int]] = {}
    for _, row in unmapped_df.iterrows():
        target = row["primary_label"]
        if class_name_map.get(target) not in PROXY_TAXA:
            continue
        genus = str(row["scientific_name"]).split()[0]
        hits  = bc_labels[
            bc_labels["scientific_name"]
            .astype(str)
            .str.match(rf"^{_re.escape(genus)}\s", na=False)
        ]
        if len(hits) > 0:
            proxy_map[label_to_idx[target]] = hits["bc_index"].astype(int).tolist()

    n_direct  = int(MAPPED_MASK.sum())
    n_proxy   = len(proxy_map)
    n_no_sig  = len(unmapped_labels) - n_proxy
    print(f"  Direct mapping : {n_direct}/{len(primary_labels)} species")
    print(f"  Genus proxy    : {n_proxy} species")
    print(f"  No signal      : {n_no_sig} species")

    return BC_INDICES, MAPPED_MASK, MAPPED_POS, MAPPED_BC, proxy_map


# ── Core inference ─────────────────────────────────────────────────────────────

def run_perch(
    paths: list[Path | str],
    primary_labels: list[str],
    mapped_pos: np.ndarray,
    mapped_bc_idx: np.ndarray,
    proxy_map: dict[int, list[int]],
    *,
    onnx_session=None,
    tf_infer_fn=None,
    batch_files: int = 16,
    verbose: bool = True,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Run Perch inference over a list of 60-second soundscape files.

    Exactly one of `onnx_session` or `tf_infer_fn` must be provided.

    Uses a ThreadPoolExecutor to prefetch audio I/O while GPU/CPU is busy
    with inference, hiding most of the disk latency.

    Returns
    -------
    meta_df : DataFrame
        One row per 5-second window: row_id, filename, site, hour_utc.
    scores  : float32 ndarray, shape (n_windows_total, n_classes)
        Raw Perch logits projected to competition species space.
    embs    : float32 ndarray, shape (n_windows_total, 1536)
        Perch embeddings (used by downstream heads).
    """
    assert (onnx_session is None) != (tf_infer_fn is None), (
        "Provide exactly one of onnx_session or tf_infer_fn."
    )

    n_classes = len(primary_labels)
    paths     = [Path(p) for p in paths]
    n_rows    = len(paths) * N_WINDOWS

    row_ids   = np.empty(n_rows, dtype=object)
    filenames = np.empty(n_rows, dtype=object)
    sites     = np.empty(n_rows, dtype=object)
    hours     = np.zeros(n_rows, dtype=np.int16)
    scores    = np.zeros((n_rows, n_classes), dtype=np.float32)
    embs      = np.zeros((n_rows, 1536),      dtype=np.float32)

    onnx_input_name = None
    onnx_out_map    = None
    if onnx_session is not None:
        onnx_input_name = onnx_session.get_inputs()[0].name
        onnx_out_map    = {o.name: i for i, o in enumerate(onnx_session.get_outputs())}

    iterator = (
        tqdm(range(0, len(paths), batch_files), desc="Perch inference")
        if verbose else
        range(0, len(paths), batch_files)
    )

    wr = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        # Prime the prefetch pipeline
        next_batch   = paths[0:batch_files]
        future_audio = [pool.submit(read_60s, p) for p in next_batch]

        for start in iterator:
            batch_paths  = next_batch
            batch_n      = len(batch_paths)
            batch_audio  = [f.result() for f in future_audio]

            # Kick off next batch I/O immediately
            ns = start + batch_files
            if ns < len(paths):
                next_batch   = paths[ns : ns + batch_files]
                future_audio = [pool.submit(read_60s, p) for p in next_batch]

            # Assemble batch tensor
            x  = np.empty((batch_n * N_WINDOWS, WINDOW_SAMPLES), dtype=np.float32)
            br = wr
            for bi, (path, y) in enumerate(zip(batch_paths, batch_audio)):
                meta = _parse_fname(path.name)
                stem = path.stem
                x[bi * N_WINDOWS : (bi + 1) * N_WINDOWS] = y.reshape(N_WINDOWS, WINDOW_SAMPLES)
                row_ids  [wr : wr + N_WINDOWS] = [f"{stem}_{t}" for t in range(5, 65, 5)]
                filenames[wr : wr + N_WINDOWS] = path.name
                sites    [wr : wr + N_WINDOWS] = meta["site"]
                hours    [wr : wr + N_WINDOWS] = meta["hour_utc"]
                wr += N_WINDOWS

            # ── Inference ─────────────────────────────────────────────────────
            if onnx_session is not None:
                outs   = onnx_session.run(None, {onnx_input_name: x})
                logits = outs[onnx_out_map["label"]].astype(np.float32)
                emb    = outs[onnx_out_map["embedding"]].astype(np.float32)
            else:
                import tensorflow as tf
                out    = tf_infer_fn(inputs=tf.convert_to_tensor(x))
                logits = out["label"].numpy().astype(np.float32)
                emb    = out["embedding"].numpy().astype(np.float32)

            # ── Project to competition label space ─────────────────────────────
            scores[br:wr, mapped_pos] = logits[:, mapped_bc_idx]
            embs  [br:wr]             = emb

            for pos_idx, bc_idxs in proxy_map.items():
                bc_arr = np.array(bc_idxs, dtype=np.int32)
                scores[br:wr, pos_idx] = logits[:, bc_arr].max(axis=1)

            del x, logits, emb, batch_audio
            gc.collect()

    meta_df = pd.DataFrame({
        "row_id"  : row_ids,
        "filename": filenames,
        "site"    : sites,
        "hour_utc": hours,
    })
    return meta_df, scores, embs
