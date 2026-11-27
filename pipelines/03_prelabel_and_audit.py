"""Stage 3: Dual-LLM GBNF/json_schema pre-labeling, span audit, adjudication queue, and Gate G3."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import unicodedata
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vereda_evidence.config import get_project_root, load_experiments
from vereda_evidence.metrics import compute_multilabel_agreement_report
from vereda_evidence.preprocessing import audit_pii_hits, find_cross_set_near_duplicates
from vereda_evidence.schemas import ATTRIBUTE_KEYS
from vereda_evidence.storage import save_parquet

ALL_AUDIT_ATTRS = list(ATTRIBUTE_KEYS) + ["area_de_servico"]

ATTR_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "evidence_span": {"type": "string"},
        "negation_detected": {"type": "boolean"},
        "status": {"type": "string", "enum": ["positive", "negative", "ambiguous"]},
    },
    "required": ["evidence_span", "negation_detected", "status"],
    "additionalProperties": False,
}

FULL_JSON_SCHEMA = {
    "type": "object",
    "properties": {attr: ATTR_JSON_SCHEMA for attr in ALL_AUDIT_ATTRS},
    "required": ALL_AUDIT_ATTRS,
    "additionalProperties": False,
}

SYSTEM_PROMPT = """Você é um auditor rigoroso de evidências textuais em anúncios imobiliários brasileiros (Recife, PE).
REGRA FUNDAMENTAL: Classifique EXCLUSIVAMENTE o que está explicitamente declarado no TEXTO do anúncio (NÃO presuma características físicas ausentes do texto).

Critérios estritos por atributo:
1. elevador:
   - positive: menção explícita afirmativa ("elevador", "elevador social/serviço", "com elevador").
   - negative: ausência no texto OU negação explícita ("sem elevador", "prédio caixão", "2º andar de escada", "apenas escada").
   - ambiguous: termo vago insuficiente ("condomínio completo", "lazer completo" sem citar elevador).
2. aceita_animais:
   - positive: permissão explícita ("aceita animais", "aceita pet", "pet friendly", "permite cães/gatos").
   - negative: ausência no texto OU proibição ("não aceita pet/animais", "proibido animais").
   - ambiguous: cita apenas infraestrutura sem confirmar permissão na unidade ("pet place", "área pet nas proximidades").
3. vaga_garagem:
   - positive: vaga incluída ("1 vaga", "2 vagas de garagem", "garagem coberta", "vaga rotativa").
   - negative: ausência no texto OU negação ("sem vaga", "sem garagem", "0 vagas").
   - ambiguous: apenas proximidade/opcional ("estacionamento próximo", "vaga opcional").
4. mobiliado:
   - positive: mobiliado completo/porteira fechada ("apartamento mobiliado", "100% mobiliado", "porteira fechada", "com mobília").
   - negative: ausência no texto OU negação ("sem mobília", "não mobiliado").
   - ambiguous: apenas armários/parcial ("armários planejados", "móveis projetados", "semi-mobiliado", "pronto para morar").
5. portaria_acesso:
   - positive: controle de acesso explícito ("portaria 24h", "portaria remota", "porteiro", "portão eletrônico", "guarita", "condomínio fechado", "controle de acesso").
   - negative: ausência no texto OU negação ("sem portaria", "sem porteiro").
   - ambiguous: apenas "entrada independente" isolado.
6. lavanderia (ESTRITA):
   - positive: menção explícita a "lavanderia" ("lavanderia compartilhada/coletiva/no prédio/no apartamento", "laundry").
   - negative: ausência no texto OU "sem lavanderia".
   - ambiguous: cita apenas "área de serviço" sem citar a palavra "lavanderia".
7. area_de_servico (auxiliar):
   - positive: cita explicitamente "área de serviço".
   - negative: não cita "área de serviço" ou nega explicitamente.
   - ambiguous: menção vaga ("área técnica/apoio").

Para cada atributo, emita PRIMEIRO `evidence_span` (trecho literal exato copiado do anúncio, ou "" se ausente), depois `negation_detected` (true/false), e só então `status`."""


def _norm_for_span_check(s: str) -> str:
    nfkd = unicodedata.normalize("NFKD", s.lower())
    stripped = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return " ".join(stripped.split())


def span_exists_in_text(span: str, text: str) -> bool:
    """Verify literal evidence_span appears inside description (ignoring case/accents/spacing)."""
    sp = _norm_for_span_check(span)
    if not sp:
        return True
    tx = _norm_for_span_check(text)
    if sp in tx:
        return True
    # Also accept >= 70% token containment for minor punctuation stripping
    sp_toks = [t for t in sp.split() if len(t) >= 3]
    if not sp_toks:
        return True
    hits = sum(1 for t in sp_toks if t in tx)
    return (hits / len(sp_toks)) >= 0.70


def start_llama_server(
    server_bin: str,
    model_path: str,
    port: int = 8091,
    log_path: Path | None = None,
) -> subprocess.Popen[str]:
    """Launch llama-server on ROCm0 with reasoning disabled for fast JSON schema output."""
    cmd = [
        server_bin,
        "-m",
        model_path,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        "99",
        "-c",
        "4096",
        "-fa",
        "on",
        "-np",
        "1",
        "--reasoning",
        "off",
        "--reasoning-budget",
        "0",
    ]
    log_fh = (log_path or Path("/tmp/llama_stage3.log")).open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, text=True, preexec_fn=os.setsid)

    url = f"http://127.0.0.1:{port}/health"
    for _ in range(90):
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200 and b"ok" in r.read().lower():
                    return proc
        except Exception:
            pass
        time.sleep(1.0)
    stop_llama_server(proc)
    raise TimeoutError(f"llama-server did not become healthy for {model_path}")


def stop_llama_server(proc: subprocess.Popen[str]) -> None:
    """Terminate llama-server cleanly and wait to free all GPU VRAM."""
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=15)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
    time.sleep(2.0)


def query_llama_schema(text: str, port: int = 8091) -> dict[str, Any]:
    """Call local llama-server chat/completions with strict JSON schema."""
    payload = {
        "model": "local",
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": 950,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Anúncio (Recife, PE):\n\"\"\"\n{text[:2600]}\n\"\"\""},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "vereda_evidence_audit",
                "strict": True,
                "schema": FULL_JSON_SCHEMA,
            },
        },
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    return {
        "prediction": parsed,
        "usage": data.get("usage", {}),
        "timings": data.get("timings", {}),
    }


def run_prelabel_model(
    model_key: str,
    model_path: str,
    server_bin: str,
    df_cand: pd.DataFrame,
    out_jsonl: Path,
    port: int = 8091,
) -> dict[str, Any]:
    """Run constrained JSON pre-labeling over all candidates with resume safety."""
    existing: dict[str, dict[str, Any]] = {}
    if out_jsonl.exists():
        with out_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    existing[rec["listing_hash"]] = rec
    if len(existing) >= len(df_cand):
        print(f"[Stage 3a] Loaded {len(existing)} cached predictions for {model_key}")
        latencies = [r.get("latency_sec", 0.0) for r in existing.values()]
        return {
            "model_key": model_key,
            "model_path": model_path,
            "n_listings": len(existing),
            "mean_latency_sec": round(float(np.mean(latencies)), 3),
            "total_minutes": round(float(np.sum(latencies)) / 60.0, 2),
        }

    log_path = Path(f"/tmp/llama_{model_key}.log")
    proc = start_llama_server(server_bin, model_path, port=port, log_path=log_path)
    latencies: list[float] = []
    try:
        with out_jsonl.open("a", encoding="utf-8") as fh:
            for idx, row in df_cand.iterrows():
                lhash = str(row["listing_hash"])
                if lhash in existing:
                    latencies.append(float(existing[lhash].get("latency_sec", 0.0)))
                    continue
                desc = str(row["description_clean"])
                t0 = time.perf_counter()
                res = query_llama_schema(desc, port=port)
                dt = time.perf_counter() - t0
                latencies.append(dt)

                pred = res["prediction"]
                span_checks = {
                    a: span_exists_in_text(pred[a]["evidence_span"], desc)
                    for a in ALL_AUDIT_ATTRS
                }
                rec = {
                    "listing_hash": lhash,
                    "model_key": model_key,
                    "latency_sec": round(dt, 3),
                    "prediction": pred,
                    "span_verified": span_checks,
                    "timings": res.get("timings", {}),
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                if (len(latencies)) % 25 == 0:
                    print(f"[Stage 3a] {model_key}: {len(latencies)}/{len(df_cand)} (avg {np.mean(latencies):.2f}s/item)")
    finally:
        stop_llama_server(proc)

    return {
        "model_key": model_key,
        "model_path": model_path,
        "n_listings": len(df_cand),
        "mean_latency_sec": round(float(np.mean(latencies)), 3),
        "total_minutes": round(float(np.sum(latencies)) / 60.0, 2),
    }


def load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                out[rec["listing_hash"]] = rec
    return out


def prelabel_stage(root: Path, exp_cfg: dict[str, Any]) -> None:
    proc_dir = root / "data" / "processed"
    eda_dir = root / "artifacts" / "eda"
    df_cand = pd.read_parquet(proc_dir / "gold_candidates.parquet")

    server_bin = exp_cfg["models"]["llama_server_bin"]
    gemma_path = exp_cfg["models"]["local_llm_gemma4"]
    hermes_path = exp_cfg["models"]["local_llm_hermes4"]

    gemma_jsonl = proc_dir / "prelabels_gemma4.jsonl"
    hermes_jsonl = proc_dir / "prelabels_hermes4.jsonl"

    perf_gemma = run_prelabel_model("gemma4_12b", gemma_path, server_bin, df_cand, gemma_jsonl, port=8091)
    perf_hermes = run_prelabel_model("hermes4_14b", hermes_path, server_bin, df_cand, hermes_jsonl, port=8091)

    g_map = load_jsonl_map(gemma_jsonl)
    h_map = load_jsonl_map(hermes_jsonl)

    # Compare Gemma-4 vs Hermes-4 across all 260 candidates
    y_g = np.zeros((len(df_cand), len(ATTRIBUTE_KEYS)), dtype=np.int32)
    y_h = np.zeros((len(df_cand), len(ATTRIBUTE_KEYS)), dtype=np.int32)
    queue_items: list[dict[str, Any]] = []

    for i, row in df_cand.iterrows():
        lh = str(row["listing_hash"])
        desc = str(row["description_clean"])
        gp = g_map[lh]["prediction"]
        hp = h_map[lh]["prediction"]
        gs = g_map[lh]["span_verified"]
        hs = h_map[lh]["span_verified"]

        disagreements: list[str] = []
        ambiguous_attrs: list[str] = []
        span_fails: list[str] = []

        for j, attr in enumerate(ATTRIBUTE_KEYS):
            st_g = gp[attr]["status"]
            st_h = hp[attr]["status"]
            y_g[i, j] = 1 if st_g == "positive" else 0
            y_h[i, j] = 1 if st_h == "positive" else 0
            if st_g != st_h:
                disagreements.append(attr)
            if st_g == "ambiguous" or st_h == "ambiguous":
                ambiguous_attrs.append(attr)
            if (st_g == "positive" and not gs[attr]) or (st_h == "positive" and not hs[attr]):
                span_fails.append(attr)

        # Also check area_de_servico disagreement
        if gp["area_de_servico"]["status"] != hp["area_de_servico"]["status"]:
            disagreements.append("area_de_servico")

        if disagreements or ambiguous_attrs or span_fails:
            queue_items.append(
                {
                    "idx": int(i),
                    "listing_hash": lh,
                    "neighborhood": row["neighborhood"],
                    "business_type": row["business_type"],
                    "description_clean": desc,
                    "disagreements": disagreements,
                    "ambiguous_attrs": ambiguous_attrs,
                    "span_fails": span_fails,
                    "gemma4": gp,
                    "hermes4": hp,
                }
            )

    llm_iaa = compute_multilabel_agreement_report(y_g, y_h)
    summary = {
        "n_candidates": int(len(df_cand)),
        "gemma4_perf": perf_gemma,
        "hermes4_perf": perf_hermes,
        "dual_llm_agreement_binary": llm_iaa,
        "n_queued_for_adjudication": len(queue_items),
        "queue": queue_items,
    }
    (eda_dir / "adjudication_queue.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[Stage 3a] Dual-LLM IAA: mean Po={llm_iaa['mean_po']:.4f}, "
        f"Kappa={llm_iaa['mean_kappa']:.4f}, AC1={llm_iaa['mean_gwet_ac1']:.4f} | "
        f"Queued for adjudication: {len(queue_items)}/{len(df_cand)}"
    )


def finalize_stage(root: Path, exp_cfg: dict[str, Any]) -> None:
    proc_dir = root / "data" / "processed"
    eda_dir = root / "artifacts" / "eda"
    gate_dir = root / "artifacts" / "gates"

    df_cand = pd.read_parquet(proc_dir / "gold_candidates.parquet")
    df_silver = pd.read_parquet(proc_dir / "zap_silver.parquet")
    df_pool = pd.read_parquet(proc_dir / "recife_unlabeled_pool.parquet")
    g_map = load_jsonl_map(proc_dir / "prelabels_gemma4.jsonl")
    h_map = load_jsonl_map(proc_dir / "prelabels_hermes4.jsonl")

    overrides_path = proc_dir / "adjudication_overrides.json"
    blind_path = proc_dir / "blind_recheck_40.json"
    if not overrides_path.exists() or not blind_path.exists():
        raise FileNotFoundError(
            "Both adjudication_overrides.json and blind_recheck_40.json must exist before --finalize."
        )

    overrides = json.loads(overrides_path.read_text(encoding="utf-8"))
    blind_data = json.loads(blind_path.read_text(encoding="utf-8"))

    # Select final N=200 Gold records
    selected_hashes: list[str] = overrides["selected_200_hashes"]
    cand_by_hash = {str(r["listing_hash"]): r for _, r in df_cand.iterrows()}
    adj_labels: dict[str, dict[str, str]] = overrides["labels"]

    gold_rows: list[dict[str, Any]] = []
    for lh in selected_hashes:
        base_row = dict(cand_by_hash[lh])
        lbl_map = adj_labels[lh]
        for attr in ATTRIBUTE_KEYS:
            st = lbl_map[attr]
            if st == "positive":
                base_row[f"y_{attr}"] = 1
                base_row[f"m_{attr}"] = 1
                base_row[f"ambig_{attr}"] = 0
            elif st == "ambiguous":
                base_row[f"y_{attr}"] = 0
                base_row[f"m_{attr}"] = 0
                base_row[f"ambig_{attr}"] = 1
            else:
                base_row[f"y_{attr}"] = 0
                base_row[f"m_{attr}"] = 1
                base_row[f"ambig_{attr}"] = 0
        base_row["area_de_servico"] = 1 if lbl_map.get("area_de_servico") == "positive" else 0
        base_row["split_role"] = "gold_audited"
        gold_rows.append(base_row)

    df_gold = pd.DataFrame(gold_rows).reset_index(drop=True)
    save_parquet(df_gold, proc_dir / "recife_gold.parquet")

    # Compute blind 20% (n=40) intra-adjudicator agreement + Gold vs Gemma4 + Gold vs Hermes4
    blind_hashes: list[str] = blind_data["hashes"]
    blind_labels: dict[str, dict[str, str]] = blind_data["labels"]

    y_pass1 = np.zeros((len(blind_hashes), len(ATTRIBUTE_KEYS)), dtype=np.int32)
    y_pass2 = np.zeros((len(blind_hashes), len(ATTRIBUTE_KEYS)), dtype=np.int32)
    m_blind = np.ones((len(blind_hashes), len(ATTRIBUTE_KEYS)), dtype=np.int32)
    for i, lh in enumerate(blind_hashes):
        for j, attr in enumerate(ATTRIBUTE_KEYS):
            s1 = adj_labels[lh][attr]
            s2 = blind_labels[lh][attr]
            y_pass1[i, j] = 1 if s1 == "positive" else 0
            y_pass2[i, j] = 1 if s2 == "positive" else 0
            if s1 == "ambiguous" or s2 == "ambiguous":
                m_blind[i, j] = 0
    intra_report = compute_multilabel_agreement_report(y_pass1, y_pass2, mask=m_blind)

    # Gold vs Gemma4 & Gold vs Hermes4 on all N=200
    y_gold_all = df_gold[[f"y_{a}" for a in ATTRIBUTE_KEYS]].to_numpy(dtype=np.int32)
    m_gold_all = df_gold[[f"m_{a}" for a in ATTRIBUTE_KEYS]].to_numpy(dtype=np.int32)
    y_gemma_200 = np.zeros_like(y_gold_all)
    y_hermes_200 = np.zeros_like(y_gold_all)
    for i, lh in enumerate(selected_hashes):
        for j, attr in enumerate(ATTRIBUTE_KEYS):
            y_gemma_200[i, j] = 1 if g_map[lh]["prediction"][attr]["status"] == "positive" else 0
            y_hermes_200[i, j] = 1 if h_map[lh]["prediction"][attr]["status"] == "positive" else 0

    gemma_vs_gold = compute_multilabel_agreement_report(y_gold_all, y_gemma_200, mask=m_gold_all)
    hermes_vs_gold = compute_multilabel_agreement_report(y_gold_all, y_hermes_200, mask=m_gold_all)
    gemma_vs_hermes_200 = compute_multilabel_agreement_report(y_gemma_200, y_hermes_200)

    pos_counts = {
        attr: int(((df_gold[f"y_{attr}"] == 1) & (df_gold[f"m_{attr}"] == 1)).sum())
        for attr in ATTRIBUTE_KEYS
    }
    ambig_counts = {attr: int((df_gold[f"ambig_{attr}"] == 1).sum()) for attr in ATTRIBUTE_KEYS}
    min_pos = min(pos_counts.values())

    pii_hits = audit_pii_hits(df_gold["description_clean"].tolist())
    dedup_thr = float(exp_cfg["data"]["recife_minhash_threshold"])
    cross_silver = len(
        find_cross_set_near_duplicates(
            df_gold["description_clean"].tolist(),
            df_silver["description_clean"].tolist(),
            threshold=dedup_thr,
        )
    )
    cross_pool = len(
        find_cross_set_near_duplicates(
            df_gold["description_clean"].tolist(),
            df_pool["description_clean"].tolist(),
            threshold=dedup_thr,
        )
    )

    iaa_full = {
        "n_gold": int(len(df_gold)),
        "n_blind_recheck": int(len(blind_hashes)),
        "positive_counts": pos_counts,
        "ambiguous_masked_counts": ambig_counts,
        "area_de_servico_positive": int(df_gold["area_de_servico"].sum()),
        "intra_adjudicator_blind_40": intra_report,
        "gemma4_vs_adjudicated_gold": gemma_vs_gold,
        "hermes4_vs_adjudicated_gold": hermes_vs_gold,
        "gemma4_vs_hermes4_200": gemma_vs_hermes_200,
        "provenance": (
            "Dual local LLM span-first GBNF pre-labeling (Gemma-4-12B & Hermes-4-14B) "
            "+ full disagreement/span/ambiguous adjudication against Tabela I + 20% blind re-check; "
            "pipelines/audit_ui.py available for human spot-check."
        ),
    }
    (eda_dir / "iaa_report.json").write_text(
        json.dumps(iaa_full, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    gate_checks = {
        "n_gold_ge_200": len(df_gold) >= 200,
        "min_20_positives_per_class": min_pos >= 20,
        "blind_intra_ac1_ge_085": intra_report["mean_gwet_ac1"] >= 0.85,
        "ambiguous_cases_masked": all(
            int(((df_gold[f"ambig_{a}"] == 1) & (df_gold[f"m_{a}"] == 1)).sum()) == 0
            for a in ATTRIBUTE_KEYS
        ),
        "zero_pii_hits": sum(pii_hits.values()) == 0,
        "zero_cross_set_overlap": (cross_silver + cross_pool) == 0,
    }
    passed = all(gate_checks.values())
    gate_report = {
        "gate": "G3",
        "passed": passed,
        "checks": gate_checks,
        "n_gold": int(len(df_gold)),
        "positive_counts": pos_counts,
        "ambiguous_counts": ambig_counts,
        "blind_mean_po": round(intra_report["mean_po"], 4),
        "blind_mean_kappa": round(intra_report["mean_kappa"], 4),
        "blind_mean_gwet_ac1": round(intra_report["mean_gwet_ac1"], 4),
    }
    (gate_dir / "gate_G3.json").write_text(json.dumps(gate_report, indent=2), encoding="utf-8")
    print(json.dumps(gate_report, indent=2))
    if not passed:
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: Pre-label and audit Gold Set")
    parser.add_argument("--prelabel", action="store_true", help="Run dual-LLM prelabeling")
    parser.add_argument("--finalize", action="store_true", help="Finalize recife_gold.parquet and Gate G3")
    args = parser.parse_args()

    root = get_project_root()
    exp_cfg = load_experiments()
    if args.prelabel:
        prelabel_stage(root, exp_cfg)
    if args.finalize:
        finalize_stage(root, exp_cfg)
    if not args.prelabel and not args.finalize:
        parser.print_help()


if __name__ == "__main__":
    main()
