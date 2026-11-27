"""Stage 1: Download, clean, deduplicate, anchor, and group-split Kaggle Two Sigma Connect."""

from __future__ import annotations

import json
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from vereda_evidence.config import get_project_root, load_experiments, load_taxonomy
from vereda_evidence.preprocessing import (
    audit_pii_hits,
    clean_html_text,
    count_alnum_chars,
    deduplicate_texts_minhash,
    sanitize_pii,
    sha256_listing_hash,
)
from vereda_evidence.schemas import ATTRIBUTE_KEYS
from vereda_evidence.storage import save_parquet
from vereda_evidence.weak_supervision import LexicalNegExMatcher, generate_tristate_labels


def download_two_sigma_train_json(raw_dir: Path, urls: list[str]) -> Path:
    """Download and extract train.json from public Kaggle dataset mirror."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    target_json = raw_dir / "two_sigma_train.json"
    if target_json.exists() and target_json.stat().st_size > 50_000_000:
        return target_json

    zip_path = raw_dir / "two_sigma_dataset.zip"
    last_err: Exception | None = None
    for url in urls:
        try:
            print(f"[Stage 1] Downloading Kaggle dataset from {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, zip_path.open("wb") as fh:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
            with zipfile.ZipFile(zip_path, "r") as zf:
                candidates = [n for n in zf.namelist() if n.endswith("train.json")]
                if not candidates:
                    raise FileNotFoundError(f"train.json not found in {zf.namelist()}")
                member = candidates[0]
                with zf.open(member) as src, target_json.open("wb") as dst:
                    while True:
                        buf = src.read(1024 * 1024)
                        if not buf:
                            break
                        dst.write(buf)
            if zip_path.exists():
                zip_path.unlink()
            return target_json
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"[Stage 1] Download failed for {url}: {exc}")
    raise RuntimeError(f"All Kaggle download URLs failed: {last_err}")


def assign_grouped_splits(
    building_ids: list[str],
    listing_hashes: list[str],
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> list[str]:
    """Split rows into train/val/test without letting non-'0' building_id cross splits."""
    group_to_indices: dict[str, list[int]] = {}
    for idx, (bid, lhash) in enumerate(zip(building_ids, listing_hashes)):
        bid_clean = str(bid or "").strip()
        if not bid_clean or bid_clean in {"0", "nan", "None", "null"}:
            key = f"singleton_{lhash}_{idx}"
        else:
            key = f"bldg_{bid_clean}"
        group_to_indices.setdefault(key, []).append(idx)

    keys = sorted(group_to_indices.keys())
    rng = np.random.RandomState(seed)
    rng.shuffle(keys)

    total = len(building_ids)
    target_train = int(round(ratios[0] * total))
    target_val = int(round(ratios[1] * total))

    splits = [""] * total
    counts = {"train": 0, "val": 0, "test": 0}
    for k in keys:
        idxs = group_to_indices[k]
        if counts["train"] < target_train:
            sp = "train"
        elif counts["val"] < target_val:
            sp = "val"
        else:
            sp = "test"
        for i in idxs:
            splits[i] = sp
        counts[sp] += len(idxs)
    return splits


def main() -> None:
    root = get_project_root()
    exp_cfg = load_experiments()
    tax_cfg = load_taxonomy()

    raw_dir = root / "data" / "raw"
    proc_dir = root / "data" / "processed"
    eda_dir = root / "artifacts" / "eda"
    gate_dir = root / "artifacts" / "gates"
    proc_dir.mkdir(parents=True, exist_ok=True)
    eda_dir.mkdir(parents=True, exist_ok=True)
    gate_dir.mkdir(parents=True, exist_ok=True)

    train_json = download_two_sigma_train_json(raw_dir, exp_cfg["data"]["kaggle_dataset_urls"])
    print(f"[Stage 1] Reading {train_json} ...")
    df_raw = pd.read_json(train_json)
    n_raw = len(df_raw)
    print(f"[Stage 1] Raw rows: {n_raw}")

    # Inspect feature counts & clean descriptions
    feat_counter: Counter[str] = Counter()
    cleaned_rows: list[dict[str, object]] = []
    short_discarded = 0

    for row in df_raw.itertuples(index=False):
        raw_desc = getattr(row, "description", "") or ""
        clean_desc = sanitize_pii(clean_html_text(str(raw_desc)))
        if count_alnum_chars(clean_desc) < 25:
            short_discarded += 1
            continue

        raw_feats = getattr(row, "features", [])
        if not isinstance(raw_feats, list):
            raw_feats = []
        norm_feats = [str(f).strip().lower() for f in raw_feats if str(f).strip()]
        feat_counter.update(norm_feats)

        bid = str(getattr(row, "building_id", "0") or "0").strip()
        price_val = getattr(row, "price", None)
        cleaned_rows.append(
            {
                "listing_hash": sha256_listing_hash(clean_desc),
                "source": "kaggle",
                "lang": "en",
                "neighborhood": str(getattr(row, "display_address", "") or "").strip() or None,
                "business_type": "rental",
                "price": float(price_val) if price_val is not None and np.isfinite(float(price_val)) else None,
                "area_m2": None,
                "description_clean": clean_desc,
                "building_id": bid,
                "raw_features_norm": norm_feats,
            }
        )

    texts_for_dedup = [str(r["description_clean"]) for r in cleaned_rows]
    kept_indices, dedup_stats = deduplicate_texts_minhash(
        texts_for_dedup,
        threshold=float(exp_cfg["data"]["kaggle_minhash_threshold"]),
        shingle_size=int(exp_cfg["data"]["kaggle_shingle_size"]),
    )
    print(f"[Stage 1] Dedup stats: {dedup_stats}")

    # Map features + EN lexical NegEx anchoring
    feat_maps: dict[str, set[str]] = {
        attr: {s.lower() for s in tax_cfg["kaggle_features_map"].get(attr, [])}
        for attr in ATTRIBUTE_KEYS
    }
    matcher = LexicalNegExMatcher(tax_cfg)

    records: list[dict[str, object]] = []
    for idx in kept_indices:
        item = cleaned_rows[idx]
        desc = str(item["description_clean"])
        feat_set = set(item["raw_features_norm"])  # type: ignore[arg-type]
        outcomes = matcher.match_all(desc, "en")

        rec: dict[str, object] = {
            "listing_hash": item["listing_hash"],
            "source": "kaggle",
            "lang": "en",
            "neighborhood": item["neighborhood"],
            "business_type": "rental",
            "price": item["price"],
            "area_m2": item["area_m2"],
            "description_clean": desc,
            "building_id": item["building_id"],
            "area_de_servico": 0,
            "struct_area_de_servico": False,
        }
        for attr in ATTRIBUTE_KEYS:
            # Exact feature match or substring match for known garage/laundry variants
            f_vocab = feat_maps[attr]
            s_flag = any((ft in f_vocab) or any(tok in ft for tok in f_vocab) for ft in feat_set)
            y_ic, m_ic, amb_ic = generate_tristate_labels(s_flag, outcomes[attr])
            rec[f"struct_{attr}"] = bool(s_flag)
            rec[f"y_{attr}"] = int(y_ic)
            rec[f"m_{attr}"] = int(m_ic)
            rec[f"ambig_{attr}"] = int(amb_ic)
        records.append(rec)

    df_out = pd.DataFrame(records)
    splits = assign_grouped_splits(
        df_out["building_id"].tolist(),
        df_out["listing_hash"].tolist(),
        ratios=tuple(exp_cfg["data"]["kaggle_splits"]),  # type: ignore[arg-type]
        seed=int(exp_cfg["seed"]),
    )
    df_out["split"] = splits

    # Verify Gate G1 checks
    tr_df = df_out[df_out["split"] == "train"]
    va_df = df_out[df_out["split"] == "val"]
    te_df = df_out[df_out["split"] == "test"]

    hash_overlap = (
        len(set(tr_df["listing_hash"]) & set(va_df["listing_hash"]))
        + len(set(tr_df["listing_hash"]) & set(te_df["listing_hash"]))
        + len(set(va_df["listing_hash"]) & set(te_df["listing_hash"]))
    )

    def _non_zero_bids(sub: pd.DataFrame) -> set[str]:
        return {str(b) for b in sub["building_id"] if str(b) not in {"0", "", "None", "nan"}}

    bid_tr, bid_va, bid_te = _non_zero_bids(tr_df), _non_zero_bids(va_df), _non_zero_bids(te_df)
    bid_overlap = len(bid_tr & bid_va) + len(bid_tr & bid_te) + len(bid_va & bid_te)

    attr_summary: dict[str, dict[str, int | float]] = {}
    min_train_pos = 10**9
    for attr in ATTRIBUTE_KEYS:
        s_all = int(df_out[f"struct_{attr}"].sum())
        y_pos_all = int(((df_out[f"y_{attr}"] == 1) & (df_out[f"m_{attr}"] == 1)).sum())
        y_neg_all = int(((df_out[f"y_{attr}"] == 0) & (df_out[f"m_{attr}"] == 1)).sum())
        masked_all = int((df_out[f"m_{attr}"] == 0).sum())
        tr_pos = int(((tr_df[f"y_{attr}"] == 1) & (tr_df[f"m_{attr}"] == 1)).sum())
        min_train_pos = min(min_train_pos, tr_pos)
        attr_summary[attr] = {
            "struct_positive_total": s_all,
            "anchored_positive_total": y_pos_all,
            "reliable_negative_total": y_neg_all,
            "masked_total": masked_all,
            "masked_pct": round(100.0 * masked_all / len(df_out), 2),
            "train_anchored_positive": tr_pos,
            "val_anchored_positive": int(((va_df[f"y_{attr}"] == 1) & (va_df[f"m_{attr}"] == 1)).sum()),
            "test_anchored_positive": int(((te_df[f"y_{attr}"] == 1) & (te_df[f"m_{attr}"] == 1)).sum()),
        }

    pii_hits = audit_pii_hits(df_out["description_clean"].tolist())
    out_pq = save_parquet(df_out, proc_dir / "kaggle_clean.parquet")

    summary = {
        "n_raw": n_raw,
        "short_discarded": short_discarded,
        "dedup_stats": dedup_stats,
        "split_counts": {
            "train": int(len(tr_df)),
            "val": int(len(va_df)),
            "test": int(len(te_df)),
        },
        "top_50_features": [{"feature": k, "count": int(v)} for k, v in feat_counter.most_common(50)],
        "attributes": attr_summary,
        "pii_audit_hits": pii_hits,
        "parquet_path": str(out_pq),
    }
    (eda_dir / "kaggle_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    gate_checks = {
        "zero_hash_overlap": hash_overlap == 0,
        "zero_building_id_overlap": bid_overlap == 0,
        "min_100_anchored_positives_in_train": min_train_pos >= 100,
        "zero_pii_hits": sum(pii_hits.values()) == 0,
    }
    passed = all(gate_checks.values())
    gate_report = {
        "gate": "G1",
        "passed": passed,
        "checks": gate_checks,
        "min_train_anchored_positive": min_train_pos,
        "split_counts": summary["split_counts"],
    }
    (gate_dir / "gate_G1.json").write_text(json.dumps(gate_report, indent=2), encoding="utf-8")
    print(json.dumps(gate_report, indent=2))
    if not passed:
        print("[Stage 1] Top 50 features for Fallback F1 inspection:")
        print(json.dumps(summary["top_50_features"], indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
