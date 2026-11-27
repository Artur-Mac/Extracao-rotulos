"""Parquet and DuckDB storage helpers for unified tabular contracts."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import duckdb
import numpy as np
import pandas as pd

from vereda_evidence.schemas import ATTRIBUTE_KEYS, ListingEvidenceReport


def save_parquet(df: pd.DataFrame, path: str | Path) -> Path:
    """Persist DataFrame to Parquet, creating parent directories."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return out


def load_parquet(path: str | Path) -> pd.DataFrame:
    """Load DataFrame from Parquet."""
    return pd.read_parquet(Path(path))


def extract_label_and_mask_arrays(
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (Y, M) matrices of shape (N, 6) in canonical attribute order."""
    y_cols = [f"y_{attr}" for attr in ATTRIBUTE_KEYS]
    m_cols = [f"m_{attr}" for attr in ATTRIBUTE_KEYS]
    y = df[y_cols].to_numpy(dtype=np.float32)
    m = df[m_cols].to_numpy(dtype=np.float32)
    return y, m


def extract_struct_array(df: pd.DataFrame) -> np.ndarray:
    """Extract structured portal flags (N, 6) with -1 for missing/None."""
    out = np.full((len(df), len(ATTRIBUTE_KEYS)), -1, dtype=np.int8)
    for j, attr in enumerate(ATTRIBUTE_KEYS):
        col = f"struct_{attr}"
        if col in df.columns:
            vals = df[col].tolist()
            for i, v in enumerate(vals):
                if v is True or v == 1:
                    out[i, j] = 1
                elif v is False or v == 0:
                    out[i, j] = 0
    return out


def save_reports_to_duckdb_and_parquet(
    reports: Iterable[ListingEvidenceReport],
    duckdb_path: str | Path,
    parquet_path: str | Path | None = None,
    table_name: str = "listing_evidence_reports",
) -> tuple[Path, Path | None]:
    """Flatten ListingEvidenceReport instances into DuckDB and optional Parquet."""
    rows: list[dict[str, object]] = []
    for rep in reports:
        base: dict[str, object] = {
            "listing_hash": rep.listing_hash,
            "model_id": rep.model_id,
            "temperature_tau": rep.temperature_tau,
            "taxonomy_version": rep.taxonomy_version,
            "area_de_servico_flag": rep.area_de_servico_flag,
            "discrepancy_score": rep.discrepancy_score,
        }
        for attr in ATTRIBUTE_KEYS:
            ev = rep.attributes[attr]
            base[f"{attr}_prob_raw"] = ev.prob_raw
            base[f"{attr}_prob_calibrated"] = ev.prob_calibrated
            base[f"{attr}_predicted_present"] = ev.predicted_present
            base[f"{attr}_structured_portal_flag"] = ev.structured_portal_flag
            base[f"{attr}_discrepancy_type"] = ev.discrepancy_type
            base[f"{attr}_negation_cue_detected"] = ev.negation_cue_detected
            base[f"{attr}_rationale_clause"] = ev.rationale_clause
            base[f"{attr}_rationale_loo_delta"] = ev.rationale_loo_delta
        rows.append(base)

    df = pd.DataFrame(rows)
    db_file = Path(duckdb_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(db_file)) as con:
        con.register("reports_df", df)
        con.execute(f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM reports_df")

    pq_file: Path | None = None
    if parquet_path is not None:
        pq_file = save_parquet(df, parquet_path)
    return db_file, pq_file
