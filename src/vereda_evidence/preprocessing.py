"""HTML cleaning, LGPD PII scrubbing, text normalization, and MinHash deduplication."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Iterable, Sequence

from bs4 import BeautifulSoup
from datasketch import MinHash, MinHashLSH

_BR_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_HTML_TAG_HINT_RE = re.compile(r"<[a-zA-Z!/][^>]*>")

# Strict LGPD PII patterns
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_BR_PHONE_RE = re.compile(
    r"(?:(?:\+?55[\s\-]?)?(?:\(?\d{2}\)?[\s\-]?)?(?:9\s*)?\d{4}[\s.\-]?\d{4})"
)
_CRECI_RE = re.compile(
    r"\bCRECI(?:[\s:/\-]*(?:[A-Z]{2}))?[\s:/\-]*\d{3,7}(?:[\-/]?[A-Z0-9])?\b",
    re.IGNORECASE,
)
_CPF_RE = re.compile(r"\b\d{3}\.\d{3}\.\d{3}\-\d{2}\b")
_CNPJ_RE = re.compile(r"\b\d{2}\.\d{3}\.\d{3}/\d{4}\-\d{2}\b")
_INSTAGRAM_HANDLE_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_.]{3,30}\b")
_WHATSAPP_LINE_RE = re.compile(
    r"(?i)\b(?:whatsapp|whats|zap|fone|telefone|ligue|fale\s+com|corretor(?:a)?\s*:|atendimento\s*:|agende\s+(?:sua\s+)?visita\s+com)\b[^.\n]{0,80}"
)
_WEBSITE_REDACTED_RE = re.compile(r"\bwebsite[_\s]?redacted\b", re.IGNORECASE)


def clean_html_text(raw_html: str | None) -> str:
    """Strip HTML tags while preserving sentence boundaries and line breaks."""
    if not raw_html:
        return ""
    text = str(raw_html)
    # Replace block/line tags with newlines before parsing so clauses stay separated.
    text = re.sub(r"(?i)<\s*br\s*/?\s*>", "\n", text)
    text = re.sub(r"(?i)</\s*(?:p|li|div|h[1-6]|tr)\s*>", "\n", text)
    if _HTML_TAG_HINT_RE.search(text):
        soup = BeautifulSoup(text, "lxml")
        text = soup.get_text(separator=" ")
    text = text.replace("\xa0", " ")
    text = _WEBSITE_REDACTED_RE.sub(" ", text)
    lines = [_BR_WHITESPACE_RE.sub(" ", ln).strip() for ln in text.splitlines()]
    cleaned = "\n".join(ln for ln in lines if ln)
    return _MULTI_NEWLINE_RE.sub("\n\n", cleaned).strip()


def sanitize_pii(text: str) -> str:
    """Redact personal contact data (LGPD Art. 7, §4 compliance)."""
    if not text:
        return ""
    out = text
    out = _URL_RE.sub(" [URL_REMOVIDA] ", out)
    out = _EMAIL_RE.sub(" [EMAIL_REMOVIDO] ", out)
    out = _CPF_RE.sub(" [DOC_REMOVIDO] ", out)
    out = _CNPJ_RE.sub(" [DOC_REMOVIDO] ", out)
    out = _CRECI_RE.sub(" [CRECI_REMOVIDO] ", out)
    out = _INSTAGRAM_HANDLE_RE.sub(" [CONTATO_REMOVIDO] ", out)
    # Only redact phone-like sequences with at least 8 digits.
    def _phone_sub(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        if len(digits) >= 8:
            return " [TELEFONE_REMOVIDO] "
        return match.group(0)

    out = _BR_PHONE_RE.sub(_phone_sub, out)
    out = _WHATSAPP_LINE_RE.sub(
        lambda m: " [CONTATO_CORRETOR_REMOVIDO] "
        if any(tok in m.group(0).lower() for tok in ("TELEFONE_REMOVIDO", "EMAIL_REMOVIDO", "whats", "zap", "corretor"))
        or re.search(r"\d{4}", m.group(0))
        else m.group(0),
        out,
    )
    lines = [_BR_WHITESPACE_RE.sub(" ", ln).strip() for ln in out.splitlines()]
    return "\n".join(ln for ln in lines if ln).strip()


def audit_pii_hits(texts: Iterable[str]) -> dict[str, int]:
    """Scan texts for any residual PII leaks (must return all zeros after sanitize_pii)."""
    hits = {
        "email": 0,
        "url": 0,
        "phone": 0,
        "creci": 0,
        "cpf": 0,
        "cnpj": 0,
    }
    for t in texts:
        if not t:
            continue
        if _EMAIL_RE.search(t):
            hits["email"] += 1
        if _URL_RE.search(t):
            hits["url"] += 1
        for m in _BR_PHONE_RE.finditer(t):
            if len(re.sub(r"\D", "", m.group(0))) >= 8:
                hits["phone"] += 1
                break
        if _CRECI_RE.search(t):
            hits["creci"] += 1
        if _CPF_RE.search(t):
            hits["cpf"] += 1
        if _CNPJ_RE.search(t):
            hits["cnpj"] += 1
    return hits


def normalize_for_hashing(text: str) -> str:
    """Lowercase, strip accents, and collapse non-alphanumeric characters for dedup."""
    norm = unicodedata.normalize("NFKD", text.lower())
    norm = "".join(ch for ch in norm if not unicodedata.combining(ch))
    norm = re.sub(r"[^a-z0-9\s]", " ", norm)
    return re.sub(r"\s+", " ", norm).strip()


def sha256_listing_hash(text: str) -> str:
    """Deterministic SHA-256 hex digest of normalized text."""
    norm = normalize_for_hashing(text)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def count_alnum_chars(text: str) -> int:
    """Count alphanumeric characters in text."""
    return sum(1 for ch in text if ch.isalnum())


def build_minhash(
    text: str,
    shingle_size: int = 5,
    num_perm: int = 128,
) -> MinHash:
    """Compute word-shingle MinHash signature for near-duplicate detection."""
    mh = MinHash(num_perm=num_perm)
    tokens = normalize_for_hashing(text).split()
    if not tokens:
        mh.update(b"")
        return mh
    if len(tokens) <= shingle_size:
        shingles = {" ".join(tokens)}
    else:
        shingles = {
            " ".join(tokens[i : i + shingle_size])
            for i in range(len(tokens) - shingle_size + 1)
        }
    for sh in shingles:
        mh.update(sh.encode("utf-8"))
    return mh


def token_jaccard(text_a: str, text_b: str, shingle_size: int = 5) -> float:
    """Exact Jaccard similarity of word shingles between two texts."""
    ta = normalize_for_hashing(text_a).split()
    tb = normalize_for_hashing(text_b).split()
    sa = {" ".join(ta[i : i + shingle_size]) for i in range(max(1, len(ta) - shingle_size + 1))} if ta else set()
    sb = {" ".join(tb[i : i + shingle_size]) for i in range(max(1, len(tb) - shingle_size + 1))} if tb else set()
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def deduplicate_texts_minhash(
    texts: Sequence[str],
    threshold: float = 0.85,
    shingle_size: int = 5,
    num_perm: int = 128,
) -> tuple[list[int], dict[str, int]]:
    """Return sorted kept indices after exact SHA-256 + MinHash LSH deduplication."""
    seen_hashes: dict[str, int] = {}
    unique_idx: list[int] = []
    exact_dups = 0
    for idx, txt in enumerate(texts):
        h = sha256_listing_hash(txt)
        if h in seen_hashes:
            exact_dups += 1
            continue
        seen_hashes[h] = idx
        unique_idx.append(idx)

    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    kept_indices: list[int] = []
    near_dups = 0
    for idx in unique_idx:
        mh = build_minhash(texts[idx], shingle_size=shingle_size, num_perm=num_perm)
        candidates = lsh.query(mh)
        # Verify exact shingle Jaccard against LSH candidates to prevent false positives.
        is_dup = False
        for cand_key in candidates:
            cand_idx = int(cand_key)
            if token_jaccard(texts[idx], texts[cand_idx], shingle_size=shingle_size) >= threshold:
                is_dup = True
                break
        if is_dup:
            near_dups += 1
            continue
        lsh.insert(str(idx), mh)
        kept_indices.append(idx)

    stats = {
        "total_input": len(texts),
        "exact_duplicates_removed": exact_dups,
        "near_duplicates_removed": near_dups,
        "kept_unique": len(kept_indices),
    }
    return kept_indices, stats


def find_cross_set_near_duplicates(
    query_texts: Sequence[str],
    reference_texts: Sequence[str],
    threshold: float = 0.80,
    shingle_size: int = 5,
    num_perm: int = 128,
) -> list[tuple[int, int, float]]:
    """Verify zero near-duplicate overlap between disjoint dataset splits."""
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    for j, ref in enumerate(reference_texts):
        lsh.insert(str(j), build_minhash(ref, shingle_size=shingle_size, num_perm=num_perm))

    collisions: list[tuple[int, int, float]] = []
    for i, q in enumerate(query_texts):
        mh = build_minhash(q, shingle_size=shingle_size, num_perm=num_perm)
        for cand in lsh.query(mh):
            j = int(cand)
            sim = token_jaccard(q, reference_texts[j], shingle_size=shingle_size)
            if sim >= threshold:
                collisions.append((i, j, sim))
    return collisions
