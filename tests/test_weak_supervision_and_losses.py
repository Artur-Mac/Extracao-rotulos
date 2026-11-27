"""Tests for NegEx clause-bounded negation guard, tri-state mask, and zero-gradient masking in BCE/ASL."""

from __future__ import annotations

import torch

from vereda_evidence.models.lexical import LexicalNegExExtractor
from vereda_evidence.models.transformer import MaskedASL, MaskedWeightedBCE
from vereda_evidence.weak_supervision import LexicalNegExMatcher, generate_tristate_labels


def test_negex_pt_and_en_clause_boundaries() -> None:
    matcher = LexicalNegExMatcher()

    # Contrastive boundary ("mas") must prevent "não" from bleeding into the next attribute!
    txt = "Não aceita animais, mas possui elevador social e 1 vaga de garagem."
    out_pets = matcher.match_attribute(txt, "aceita_animais", "pt")
    out_elev = matcher.match_attribute(txt, "elevador", "pt")
    out_vaga = matcher.match_attribute(txt, "vaga_garagem", "pt")

    assert out_pets.affirmative_unnegated is False
    assert out_pets.negation_detected is True
    assert out_elev.affirmative_unnegated is True
    assert out_elev.negation_detected is False
    assert out_vaga.affirmative_unnegated is True

    # EN walk-up / no pets
    en_txt = "Bright 3rd floor walk-up with laundry in unit; sorry, no pets allowed."
    assert matcher.match_attribute(en_txt, "elevador", "en").affirmative_unnegated is False
    assert matcher.match_attribute(en_txt, "aceita_animais", "en").affirmative_unnegated is False
    assert matcher.match_attribute(en_txt, "lavanderia", "en").affirmative_unnegated is True

    # Lexical extractor modes: raw_regex gets fooled by "Não aceita pets", negex_aware does not!
    raw_ext = LexicalNegExExtractor(mode="raw_regex", lang="pt")
    neg_ext = LexicalNegExExtractor(mode="negex_aware", lang="pt")
    probs_raw = raw_ext.predict_proba(["Apartamento bom, porém não aceita pets e sem elevador."])
    probs_neg = neg_ext.predict_proba(["Apartamento bom, porém não aceita pets e sem elevador."])
    assert probs_raw[0, 1] > 0.5  # raw regex falsely triggers on "aceita pets"
    assert probs_neg[0, 1] < 0.5  # NegEx catches "não aceita pets"
    assert probs_neg[0, 0] < 0.5  # NegEx catches "sem elevador"


def test_tristate_masking_and_area_de_servico_ambiguity() -> None:
    matcher = LexicalNegExMatcher()
    oc_area = matcher.match_attribute("Apartamento com cozinha e área de serviço.", "lavanderia", "pt")
    y, m, amb = generate_tristate_labels(struct_flag=True, outcome=oc_area)
    assert (y, m, amb) == (0, 0, 1)

    oc_elev = matcher.match_attribute("Apartamento amplo com varanda.", "elevador", "pt")
    # Struct=True without text support must be masked (m=0), NOT treated as negative!
    y2, m2, amb2 = generate_tristate_labels(struct_flag=True, outcome=oc_elev)
    assert (y2, m2, amb2) == (0, 0, 0)


def test_masked_bce_and_asl_zero_gradient_on_masked_entries() -> None:
    for loss_fn in [
        MaskedWeightedBCE(pos_weight=torch.ones(6)),
        MaskedASL(gamma_pos=0.0, gamma_neg=2.0, margin=0.20),
    ]:
        logits = torch.tensor(
            [[1.2, -0.8, 0.4, 2.0, -1.5, 0.1], [-0.5, 0.9, -1.2, 0.3, 1.1, -0.3]],
            dtype=torch.float32,
            requires_grad=True,
        )
        targets = torch.tensor(
            [[1.0, 0.0, 1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]],
            dtype=torch.float32,
        )
        mask = torch.tensor(
            [[1.0, 0.0, 1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0, 0.0, 1.0]],
            dtype=torch.float32,
        )
        loss = loss_fn(logits, targets, mask)
        loss.backward()
        assert logits.grad is not None
        # Exact zero gradient wherever mask == 0!
        masked_grads = logits.grad[mask == 0.0]
        assert torch.all(masked_grads == 0.0), f"Non-zero gradient on masked entry: {masked_grads}"
        assert torch.any(logits.grad[mask == 1.0] != 0.0)
