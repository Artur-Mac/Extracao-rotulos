"""Canonical Pydantic v2 contracts for multi-label real estate evidence extraction."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

AttributeKey = Literal[
    "elevador",
    "aceita_animais",
    "vaga_garagem",
    "mobiliado",
    "portaria_acesso",
    "lavanderia",
]

ATTRIBUTE_KEYS: tuple[AttributeKey, ...] = (
    "elevador",
    "aceita_animais",
    "vaga_garagem",
    "mobiliado",
    "portaria_acesso",
    "lavanderia",
)

DiscrepancyType = Literal[
    "aligned_positive",
    "aligned_negative",
    "text_only_recovery",
    "unanchored_metadata",
    "explicit_contradiction",
    "unknown_metadata",
]


class ListingRecord(BaseModel):
    """Unified column contract across Kaggle, ZAP Silver, Gold, and Unlabeled Pool."""

    listing_hash: str
    source: Literal["kaggle", "zap", "vivareal", "quintoandar"]
    lang: Literal["en", "pt"]
    neighborhood: str | None = None
    business_type: Literal["rental", "sale"] = "rental"
    price: float | None = None
    area_m2: float | None = None
    description_clean: str
    building_id: str | None = None

    struct_elevador: bool | None = None
    struct_aceita_animais: bool | None = None
    struct_vaga_garagem: bool | None = None
    struct_mobiliado: bool | None = None
    struct_portaria_acesso: bool | None = None
    struct_lavanderia: bool | None = None

    y_elevador: int = Field(default=0, ge=0, le=1)
    y_aceita_animais: int = Field(default=0, ge=0, le=1)
    y_vaga_garagem: int = Field(default=0, ge=0, le=1)
    y_mobiliado: int = Field(default=0, ge=0, le=1)
    y_portaria_acesso: int = Field(default=0, ge=0, le=1)
    y_lavanderia: int = Field(default=0, ge=0, le=1)

    m_elevador: int = Field(default=1, ge=0, le=1)
    m_aceita_animais: int = Field(default=1, ge=0, le=1)
    m_vaga_garagem: int = Field(default=1, ge=0, le=1)
    m_mobiliado: int = Field(default=1, ge=0, le=1)
    m_portaria_acesso: int = Field(default=1, ge=0, le=1)
    m_lavanderia: int = Field(default=1, ge=0, le=1)

    ambig_elevador: int = Field(default=0, ge=0, le=1)
    ambig_aceita_animais: int = Field(default=0, ge=0, le=1)
    ambig_vaga_garagem: int = Field(default=0, ge=0, le=1)
    ambig_mobiliado: int = Field(default=0, ge=0, le=1)
    ambig_portaria_acesso: int = Field(default=0, ge=0, le=1)
    ambig_lavanderia: int = Field(default=0, ge=0, le=1)

    area_de_servico: int = Field(default=0, ge=0, le=1)
    struct_area_de_servico: bool | None = None


class AttributeEvidence(BaseModel):
    """Per-attribute calibrated prediction, discrepancy, and LOO rationale."""

    attribute: AttributeKey
    prob_raw: float = Field(ge=0.0, le=1.0)
    prob_calibrated: float = Field(ge=0.0, le=1.0)
    predicted_present: bool
    decision_threshold: float = 0.5
    structured_portal_flag: bool | None = None
    discrepancy_type: DiscrepancyType
    negation_cue_detected: bool = False
    rationale_clause: str | None = None
    rationale_loo_delta: float | None = None


class ListingEvidenceReport(BaseModel):
    """Canonical Vereda evidence & discrepancy report per listing."""

    listing_hash: str
    model_id: str
    temperature_tau: float = Field(gt=0.0)
    taxonomy_version: str = "v1.0"
    attributes: dict[AttributeKey, AttributeEvidence]
    area_de_servico_flag: bool | None = None
    discrepancy_score: float = Field(ge=0.0, le=1.0)
