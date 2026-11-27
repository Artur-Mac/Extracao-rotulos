"""Tests for Pydantic v2 contracts, HTML cleaning, LGPD PII scrubbing, and MinHash dedup."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from vereda_evidence.preprocessing import (
    audit_pii_hits,
    clean_html_text,
    deduplicate_texts_minhash,
    sanitize_pii,
    token_jaccard,
)
from vereda_evidence.schemas import ATTRIBUTE_KEYS, AttributeEvidence, ListingEvidenceReport


def test_html_clean_and_lgpd_pii_scrubbing() -> None:
    raw = (
        "<p>Apartamento em Boa Viagem com elevador social.</p><br>"
        "Contato corretor João CRECI-PE 12345-J.<br>"
        "WhatsApp: (81) 99988-7766 ou email corretor@imobiliaria.com.br.<br>"
        "Acesse https://imobiliaria.com.br/imovel/123 CPF 123.456.789-00."
    )
    cleaned = sanitize_pii(clean_html_text(raw))
    hits = audit_pii_hits([cleaned])
    assert sum(hits.values()) == 0
    assert "elevador social" in cleaned
    assert "99988" not in cleaned
    assert "corretor@imobiliaria.com.br" not in cleaned
    assert "123.456.789-00" not in cleaned


def test_minhash_deduplication_catches_exact_and_near_duplicates() -> None:
    base = (
        "Excelente apartamento para alugar em Boa Viagem com dois quartos, "
        "uma vaga de garagem coberta, elevador social e portaria vinte e quatro horas."
    )
    near_dup = (
        "Excelente apartamento para alugar em Boa Viagem com dois quartos, "
        "uma vaga de garagem coberta, elevador social e portaria vinte e quatro horas! Oferta."
    )
    distinct = (
        "Studio mobiliado na Várzea perto da UFPE com lavanderia compartilhada no prédio "
        "e aceita animais de pequeno porte."
    )
    assert token_jaccard(base, near_dup, shingle_size=5) >= 0.80
    kept, stats = deduplicate_texts_minhash([base, base, near_dup, distinct], threshold=0.80, shingle_size=5)
    assert kept == [0, 3]
    assert stats["exact_duplicates_removed"] == 1
    assert stats["near_duplicates_removed"] == 1


def test_pydantic_contracts_validation() -> None:
    attrs = {
        a: AttributeEvidence(
            attribute=a,
            prob_raw=0.85,
            prob_calibrated=0.82,
            predicted_present=True,
            structured_portal_flag=False,
            discrepancy_type="text_only_recovery",
        )
        for a in ATTRIBUTE_KEYS
    }
    rep = ListingEvidenceReport(
        listing_hash="abc123",
        model_id="test_model",
        temperature_tau=1.2,
        attributes=attrs,
        area_de_servico_flag=True,
        discrepancy_score=1.0,
    )
    assert rep.attributes["elevador"].discrepancy_type == "text_only_recovery"

    with pytest.raises(ValidationError):
        AttributeEvidence(
            attribute="elevador",
            prob_raw=1.5,
            prob_calibrated=0.5,
            predicted_present=True,
            discrepancy_type="aligned_positive",
        )
