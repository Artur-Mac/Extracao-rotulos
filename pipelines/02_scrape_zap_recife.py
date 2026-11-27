"""Stage 2: Stratified Recife listing collection (ZAP Glue API + VivaReal fallback), LGPD PII scrub, MinHash dedup, Silver + Gold candidates + Unlabeled Pool."""

from __future__ import annotations

import json
import random
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tenacity import retry, stop_after_attempt, wait_exponential

from vereda_evidence.config import get_project_root, load_experiments, load_taxonomy
from vereda_evidence.preprocessing import (
    audit_pii_hits,
    clean_html_text,
    count_alnum_chars,
    deduplicate_texts_minhash,
    find_cross_set_near_duplicates,
    sanitize_pii,
    sha256_listing_hash,
)
from vereda_evidence.schemas import ATTRIBUTE_KEYS
from vereda_evidence.storage import save_parquet
from vereda_evidence.weak_supervision import (
    LexicalNegExMatcher,
    cleanlab_mask_noisy_silver,
    generate_tristate_labels,
)

PORTAL_ENDPOINTS = {
    "zap": (
        "https://glue-api.zapimoveis.com.br/v2/listings",
        ".zapimoveis.com.br",
    ),
    "vivareal": (
        "https://glue-api.vivareal.com/v2/listings",
        ".vivareal.com.br",
    ),
}

BASE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "Chrome/130.0.0.0 Safari/537.36"
    ),
}


@retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=1.5, min=2, max=10))
def _get_json(url: str, domain_hdr: str) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={**BASE_HEADERS, "x-domain": domain_hdr})
    with urllib.request.urlopen(req, timeout=20.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def collect_recife_listings(
    raw_jsonl_path: Path,
    neighborhoods: list[str],
    target_unique_ids: int = 4000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Collect apartment IDs across 10 Recife neighborhoods & hydrate full JSON details."""
    if raw_jsonl_path.exists():
        cached: list[dict[str, Any]] = []
        with raw_jsonl_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    cached.append(json.loads(line))
        if len(cached) >= 2500:
            print(f"[Stage 2] Loaded {len(cached)} cached raw Recife listings from {raw_jsonl_path}")
            return cached

    raw_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    seen_ids: dict[str, dict[str, str]] = {}

    # Phase 1: Collect stratified IDs per neighborhood x business_type (RENTAL / SALE)
    per_nb_cap = max(350, target_unique_ids // len(neighborhoods))
    page_size = 24  # ZAP Glue API caps size <= 24-30; 24 is verified 200 OK
    for nb in neighborhoods:
        nb_ids_before = len(seen_ids)
        for biz in ("RENTAL", "SALE"):
            from_idx = 0
            pages = 0
            max_pages = 10  # up to 240 IDs per neighborhood x business
            active_portal = "zap"

            while pages < max_pages and (len(seen_ids) - nb_ids_before) < per_nb_cap:
                base_url, x_dom = PORTAL_ENDPOINTS[active_portal]
                params = {
                    "business": biz,
                    "listingType": "USED",
                    "addressCity": "Recife",
                    "addressState": "Pernambuco",
                    "addressNeighborhood": nb,
                    "size": str(page_size),
                    "from": str(from_idx),
                    "categoryPage": "RESULT",
                    "includeFields": "search(totalCount,result(listings(listing(id,unitTypes))))",
                }
                url = f"{base_url}?{urllib.parse.urlencode(params)}"
                try:
                    payload = _get_json(url, x_dom)
                except Exception as exc:  # noqa: BLE001
                    print(f"[Stage 2] Search warn ({active_portal}, {nb}, {biz}, from={from_idx}): {exc}")
                    if active_portal == "zap":
                        print("[Stage 2] Triggering Fallback F2 -> VivaReal Glue API")
                        active_portal = "vivareal"
                        continue
                    break

                listings = payload.get("search", {}).get("result", {}).get("listings", [])
                if not listings:
                    break
                for item in listings:
                    lst = item.get("listing", {})
                    lid = str(lst.get("id") or "").strip()
                    utypes = lst.get("unitTypes") or []
                    if not lid:
                        continue
                    if utypes and "APARTMENT" not in utypes and "FLAT" not in utypes and "KITNET" not in utypes:
                        continue
                    if lid not in seen_ids:
                        seen_ids[lid] = {
                            "portal": active_portal,
                            "neighborhood_query": nb,
                            "business_type": biz.lower(),
                        }
                from_idx += page_size
                pages += 1
                time.sleep(rng.uniform(0.20, 0.45))
        print(f"[Stage 2] Neighborhood '{nb}': collected {len(seen_ids) - nb_ids_before} unique apartment IDs (total={len(seen_ids)})")

    # Broaden Recife-wide apartment pages if needed
    if len(seen_ids) < 3400:
        for biz in ("RENTAL", "SALE"):
            for from_idx in range(0, 1500, page_size):
                if len(seen_ids) >= target_unique_ids:
                    break
                base_url, x_dom = PORTAL_ENDPOINTS["zap"]
                params = {
                    "business": biz,
                    "listingType": "USED",
                    "addressCity": "Recife",
                    "addressState": "Pernambuco",
                    "size": str(page_size),
                    "from": str(from_idx),
                    "categoryPage": "RESULT",
                    "includeFields": "search(totalCount,result(listings(listing(id,unitTypes,address))))",
                }
                try:
                    payload = _get_json(f"{base_url}?{urllib.parse.urlencode(params)}", x_dom)
                except Exception:  # noqa: BLE001
                    break
                listings = payload.get("search", {}).get("result", {}).get("listings", [])
                if not listings:
                    break
                for item in listings:
                    lst = item.get("listing", {})
                    lid = str(lst.get("id") or "").strip()
                    utypes = lst.get("unitTypes") or []
                    if not lid or (utypes and "APARTMENT" not in utypes and "FLAT" not in utypes):
                        continue
                    if lid not in seen_ids:
                        nb_actual = (lst.get("address") or {}).get("neighborhood") or ""
                        seen_ids[lid] = {
                            "portal": "zap",
                            "neighborhood_query": str(nb_actual),
                            "business_type": biz.lower(),
                        }
                time.sleep(rng.uniform(0.20, 0.40))

    # Phase 2: Hydrate full listing JSON (including description & amenities) in batches of 24
    all_ids = list(seen_ids.keys())
    print(f"[Stage 2] Hydrating {len(all_ids)} listings in batches of {page_size} ...")
    hydrated: list[dict[str, Any]] = []
    batch_size = page_size
    for start in range(0, len(all_ids), batch_size):
        batch_ids = all_ids[start : start + batch_size]
        portal = seen_ids[batch_ids[0]]["portal"]
        base_url, x_dom = PORTAL_ENDPOINTS[portal]
        qs = urllib.parse.urlencode(
            {"id": ",".join(batch_ids), "categoryPage": "RESULT", "size": str(batch_size)}
        )
        url = f"{base_url}?{qs}"
        try:
            payload = _get_json(url, x_dom)
        except Exception as exc:  # noqa: BLE001
            try:
                vr_url, vr_dom = PORTAL_ENDPOINTS["vivareal"]
                payload = _get_json(f"{vr_url}?{qs}", vr_dom)
            except Exception:  # noqa: BLE001
                print(f"[Stage 2] Batch {start} failed on both portals: {exc}")
                continue

        listings = payload.get("search", {}).get("result", {}).get("listings", [])
        for item in listings:
            lst = item.get("listing", {})
            lid = str(lst.get("id") or "").strip()
            meta_info = seen_ids.get(lid, {})
            hydrated.append(
                {
                    "portal_id": lid,
                    "source": meta_info.get("portal", "zap"),
                    "business_type_query": meta_info.get("business_type", "rental"),
                    "neighborhood_query": meta_info.get("neighborhood_query", ""),
                    "listing": lst,
                }
            )
        if (start // batch_size) % 20 == 0:
            print(f"[Stage 2] Hydrated {len(hydrated)} / {len(all_ids)} listings")
        time.sleep(rng.uniform(0.20, 0.40))

    with raw_jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in hydrated:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return hydrated


def parse_price_and_area(lst: dict[str, Any], biz_type: str) -> tuple[float | None, float | None]:
    """Extract numeric price (BRL) and usable area (m^2) from ZAP/VivaReal listing payload."""
    price_val: float | None = None
    for pinfo in lst.get("pricingInfos") or []:
        bt = str(pinfo.get("businessType") or "").lower()
        if bt == biz_type or price_val is None:
            raw_p = pinfo.get("price")
            if raw_p is not None:
                try:
                    price_val = float(raw_p)
                except (TypeError, ValueError):
                    pass
    areas = lst.get("usableAreas") or []
    area_val: float | None = None
    if areas:
        try:
            area_val = float(areas[0])
        except (TypeError, ValueError):
            area_val = None
    return price_val, area_val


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

    seed = int(exp_cfg["seed"])
    neighborhoods: list[str] = exp_cfg["data"]["recife_neighborhoods"]
    raw_items = collect_recife_listings(
        raw_dir / "zap_recife_raw.jsonl",
        neighborhoods=neighborhoods,
        target_unique_ids=4200,
        seed=seed,
    )

    zap_map: dict[str, set[str]] = {
        attr: set(tax_cfg["zap_amenities_map"].get(attr, []))
        for attr in list(ATTRIBUTE_KEYS) + ["area_de_servico"]
    }
    matcher = LexicalNegExMatcher(tax_cfg)

    cleaned_rows: list[dict[str, Any]] = []
    short_discarded = 0
    non_recife_discarded = 0

    for item in raw_items:
        lst = item["listing"]
        addr = lst.get("address") or {}
        city = str(addr.get("city") or "").strip().lower()
        if city and "recife" not in city:
            non_recife_discarded += 1
            continue

        title = str(lst.get("title") or "").strip()
        raw_desc = str(lst.get("description") or "").strip()
        combined_raw = f"{title}. {raw_desc}" if title and title.lower() not in raw_desc.lower() else raw_desc
        clean_desc = sanitize_pii(clean_html_text(combined_raw))
        if count_alnum_chars(clean_desc) < 45:
            short_discarded += 1
            continue

        nb = str(addr.get("neighborhood") or item.get("neighborhood_query") or "").strip() or None
        biz_raw = "sale" if any(
            str(p.get("businessType") or "").upper() == "SALE" for p in (lst.get("pricingInfos") or [])
        ) and item.get("business_type_query") == "sale" else "rental"
        price_val, area_val = parse_price_and_area(lst, biz_raw)

        amenities = {str(a).strip().upper() for a in (lst.get("amenities") or []) if a}
        parking_spaces = lst.get("parkingSpaces") or []
        has_parking_num = any(isinstance(x, (int, float)) and x >= 1 for x in parking_spaces)

        outcomes = matcher.match_all(clean_desc, "pt")
        rec: dict[str, Any] = {
            "listing_hash": sha256_listing_hash(clean_desc),
            "source": item.get("source", "zap"),
            "lang": "pt",
            "neighborhood": nb,
            "business_type": biz_raw,
            "price": price_val,
            "area_m2": area_val,
            "description_clean": clean_desc,
            "building_id": None,
        }
        for attr in ATTRIBUTE_KEYS:
            s_flag = bool(amenities & zap_map[attr])
            if attr == "vaga_garagem":
                s_flag = s_flag or has_parking_num
            y_ic, m_ic, amb_ic = generate_tristate_labels(s_flag, outcomes[attr])
            rec[f"struct_{attr}"] = s_flag
            rec[f"y_{attr}"] = int(y_ic)
            rec[f"m_{attr}"] = int(m_ic)
            rec[f"ambig_{attr}"] = int(amb_ic)

        # Auxiliary area_de_servico tracking (Pivot 5)
        s_area = bool(amenities & zap_map["area_de_servico"])
        rec["struct_area_de_servico"] = s_area
        rec["area_de_servico"] = int(outcomes["area_de_servico"].affirmative_unnegated)

        # Metadata for stratified Gold candidate sampling (never used as eval ground truth!)
        rec["_has_neg"] = any(outcomes[a].negation_detected for a in ATTRIBUTE_KEYS)
        rec["_has_text_pets"] = bool(
            outcomes["aceita_animais"].affirmative_unnegated and not outcomes["aceita_animais"].explicit_negative_hit
        )
        rec["_has_text_lav"] = bool(
            outcomes["lavanderia"].affirmative_unnegated and not outcomes["lavanderia"].explicit_negative_hit
        )
        rec["_has_ambig_trap"] = any(outcomes[a].ambiguous_hit for a in ATTRIBUTE_KEYS) or bool(
            outcomes["area_de_servico"].affirmative_unnegated
        )
        cleaned_rows.append(rec)

    # Deduplicate at Jaccard >= 0.80 so all remaining partitions are guaranteed < 0.80 apart!
    dedup_thr = float(exp_cfg["data"]["recife_minhash_threshold"])
    shingle_sz = int(exp_cfg["data"]["recife_shingle_size"])
    kept_idx, dedup_stats = deduplicate_texts_minhash(
        [r["description_clean"] for r in cleaned_rows],
        threshold=dedup_thr,
        shingle_size=shingle_sz,
    )
    print(f"[Stage 2] Recife dedup stats (Jaccard >= {dedup_thr}): {dedup_stats}")
    df = pd.DataFrame([cleaned_rows[i] for i in kept_idx]).reset_index(drop=True)

    # Strict PII check
    pii_hits = audit_pii_hits(df["description_clean"].tolist())
    assert sum(pii_hits.values()) == 0, f"PII leak detected: {pii_hits}"

    # Partition strictly disjoint sets:
    # 1) Gold Candidates (N = 260): disjoint controlled strata + uniform neighborhood sample
    # 2) ZAP Silver (N = 1,500-2,000)
    # 3) Recife Unlabeled Pool (remaining >= 1,000)
    n_total = len(df)
    n_gold_cand = int(exp_cfg["data"]["gold_candidates_size"])
    rng = np.random.RandomState(seed)

    df["sampling_stratum"] = ""
    gold_indices: list[int] = []
    used_set: set[int] = set()

    def _pick_stratum(mask_series: pd.Series, cap: int, label: str) -> int:
        pool = [i for i in df.index[mask_series].tolist() if i not in used_set]
        rng.shuffle(pool)
        picked = pool[:cap]
        for idx in picked:
            used_set.add(idx)
            gold_indices.append(idx)
            df.loc[idx, "sampling_stratum"] = label
        return len(picked)

    n_neg = _pick_stratum(df["_has_neg"], 35, "negation_stress")
    n_pets = _pick_stratum(df["_has_text_pets"], 38, "rare_pets")
    n_lav = _pick_stratum(df["_has_text_lav"], 38, "rare_lavanderia")
    n_amb = _pick_stratum(df["_has_ambig_trap"], 25, "ambig_trap")

    # Fill remainder uniformly stratified across all Recife neighborhoods
    remaining_needed = n_gold_cand - len(gold_indices)
    n_uniform = 0
    if remaining_needed > 0:
        nb_groups: dict[str, list[int]] = {}
        for i in range(n_total):
            if i not in used_set:
                nb_name = str(df.loc[i, "neighborhood"] or "Outros")
                nb_groups.setdefault(nb_name, []).append(i)
        for k in nb_groups:
            rng.shuffle(nb_groups[k])
        round_keys = sorted(nb_groups.keys())
        while len(gold_indices) < n_gold_cand and any(nb_groups.values()):
            for k in round_keys:
                if nb_groups[k] and len(gold_indices) < n_gold_cand:
                    idx = nb_groups[k].pop()
                    gold_indices.append(idx)
                    used_set.add(idx)
                    df.loc[idx, "sampling_stratum"] = "uniform_recife"
                    n_uniform += 1

    gold_set = set(gold_indices)
    non_gold_indices = [i for i in range(n_total) if i not in gold_set]
    rng.shuffle(non_gold_indices)

    n_silver_target = min(2000, max(1500, int(0.60 * len(non_gold_indices))))
    if len(non_gold_indices) - n_silver_target < 600 and len(non_gold_indices) >= 2100:
        n_silver_target = len(non_gold_indices) - 600
    silver_indices = non_gold_indices[:n_silver_target]
    pool_indices = non_gold_indices[n_silver_target:]

    df["split_role"] = ""
    df.loc[gold_indices, "split_role"] = "gold_candidate"
    df.loc[silver_indices, "split_role"] = "zap_silver"
    df.loc[pool_indices, "split_role"] = "unlabeled_pool"
    df.loc[silver_indices + pool_indices, "sampling_stratum"] = "pool_or_silver"

    # Drop temporary sampling metadata columns before saving
    helper_cols = ["_has_neg", "_has_text_pets", "_has_text_lav", "_has_ambig_trap"]
    df_clean = df.drop(columns=helper_cols)

    df_gold_cand = df_clean[df_clean["split_role"] == "gold_candidate"].reset_index(drop=True)
    df_silver = df_clean[df_clean["split_role"] == "zap_silver"].reset_index(drop=True)
    df_pool = df_clean[df_clean["split_role"] == "unlabeled_pool"].reset_index(drop=True)

    # Apply Cleanlab Confident Learning noise masking on ZAP Silver (Pivot 3 / Section 3.3)
    y_silver = df_silver[[f"y_{a}" for a in ATTRIBUTE_KEYS]].to_numpy(dtype=np.float32)
    m_silver = df_silver[[f"m_{a}" for a in ATTRIBUTE_KEYS]].to_numpy(dtype=np.float32)
    m_silver_clean, cleanlab_masked = cleanlab_mask_noisy_silver(
        df_silver["description_clean"].tolist(),
        y_silver,
        m_silver,
        seed=seed,
    )
    for j, attr in enumerate(ATTRIBUTE_KEYS):
        df_silver[f"m_{attr}"] = m_silver_clean[:, j].astype(int)

    # Verify zero near-duplicate collisions across Gold Candidates vs Silver vs Pool
    col_g_s = find_cross_set_near_duplicates(
        df_gold_cand["description_clean"].tolist(),
        df_silver["description_clean"].tolist(),
        threshold=dedup_thr,
        shingle_size=shingle_sz,
    )
    col_g_p = find_cross_set_near_duplicates(
        df_gold_cand["description_clean"].tolist(),
        df_pool["description_clean"].tolist(),
        threshold=dedup_thr,
        shingle_size=shingle_sz,
    )
    col_s_p = find_cross_set_near_duplicates(
        df_silver["description_clean"].tolist(),
        df_pool["description_clean"].tolist(),
        threshold=dedup_thr,
        shingle_size=shingle_sz,
    )
    total_cross_collisions = len(col_g_s) + len(col_g_p) + len(col_s_p)

    # Persist unified sanitized datasets
    save_parquet(df_clean, proc_dir / "zap_recife_sanitized.parquet")
    save_parquet(df_gold_cand, proc_dir / "gold_candidates.parquet")
    save_parquet(df_silver, proc_dir / "zap_silver.parquet")
    save_parquet(df_pool, proc_dir / "recife_unlabeled_pool.parquet")

    # Compute summary & Gate G2
    n_neighborhoods_present = int(df_clean["neighborhood"].dropna().nunique())
    target_nbs_present = sum(
        1 for nb in neighborhoods if nb.lower() in {str(x).lower() for x in df_clean["neighborhood"].dropna().unique()}
    )

    silver_attr_stats = {}
    for attr in ATTRIBUTE_KEYS:
        silver_attr_stats[attr] = {
            "struct_pos": int(df_silver[f"struct_{attr}"].sum()),
            "anchored_pos": int(((df_silver[f"y_{attr}"] == 1) & (df_silver[f"m_{attr}"] == 1)).sum()),
            "reliable_neg": int(((df_silver[f"y_{attr}"] == 0) & (df_silver[f"m_{attr}"] == 1)).sum()),
            "masked_total": int((df_silver[f"m_{attr}"] == 0).sum()),
            "cleanlab_extra_masked": int(cleanlab_masked[attr]),
        }

    zap_summary = {
        "raw_hydrated_count": len(raw_items),
        "non_recife_discarded": non_recife_discarded,
        "short_discarded": short_discarded,
        "dedup_stats": dedup_stats,
        "partition_counts": {
            "total_unique_recife": int(len(df_clean)),
            "gold_candidates": int(len(df_gold_cand)),
            "zap_silver": int(len(df_silver)),
            "unlabeled_pool": int(len(df_pool)),
        },
        "gold_sampling_provenance": {
            "enrichment_note": "Disjoint controlled enrichment strata + uniform Recife neighborhood sample prior to LLM/adjudicator labeling.",
            "gold_sampling_strata_counts": {
                "negation_stress": int(n_neg),
                "rare_pets": int(n_pets),
                "rare_lavanderia": int(n_lav),
                "ambig_trap": int(n_amb),
                "uniform_recife": int(n_uniform),
            },
        },
        "silver_area_de_servico_pos": int(df_silver["area_de_servico"].sum()),
        "target_neighborhoods_covered": target_nbs_present,
        "distinct_neighborhoods_total": n_neighborhoods_present,
        "neighborhood_top15": df_clean["neighborhood"].value_counts().head(15).to_dict(),
        "business_type_counts": df_clean["business_type"].value_counts().to_dict(),
        "silver_attributes": silver_attr_stats,
        "pii_audit_hits": pii_hits,
        "cross_split_minhash_collisions": total_cross_collisions,
    }
    (eda_dir / "zap_summary.json").write_text(
        json.dumps(zap_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    gate_checks = {
        "silver_ge_1500": len(df_silver) >= 1500,
        "gold_candidates_ge_250": len(df_gold_cand) >= 250,
        "at_least_8_recife_neighborhoods": target_nbs_present >= 8,
        "zero_pii_hits": sum(pii_hits.values()) == 0,
        "zero_cross_set_overlap_jaccard_080": total_cross_collisions == 0,
    }
    passed = all(gate_checks.values())
    gate_report = {
        "gate": "G2",
        "passed": passed,
        "checks": gate_checks,
        "partition_counts": zap_summary["partition_counts"],
        "target_neighborhoods_covered": target_nbs_present,
    }
    (gate_dir / "gate_G2.json").write_text(json.dumps(gate_report, indent=2), encoding="utf-8")
    print(json.dumps(gate_report, indent=2))
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
