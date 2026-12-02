"""Fast policy passage retrieval followed by local NLI classification."""

from __future__ import annotations

import re
from dataclasses import dataclass
from math import exp
from typing import Protocol

from v2.retrieval import BM25Index, SearchHit, normalize_token, split_sentences


MODEL_NAME = "cross-encoder/nli-MiniLM2-L6-H768"
QUANTITY_PATTERN = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(days?|weeks?|months?|years?|hours?|minutes?|"
    r"percent|dollars?)\b",
    re.IGNORECASE,
)
DATE_PATTERN = re.compile(
    r"\b(?:\d{4}-\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}/\d{2,4})\b"
)
NUMBER_PATTERN = re.compile(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b")
NEGATION_PATTERN = re.compile(
    r"\b(?:no|not|never|neither|nor|without|cannot|can't|couldn't|"
    r"doesn't|don't|isn't|aren't|wasn't|weren't|won't|wouldn't|"
    r"shouldn't|mustn't)\b",
    re.IGNORECASE,
)
DIAGNOSTIC_STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "of", "to", "from",
    "with", "in", "on", "at", "by", "as", "is", "are", "was", "were", "be",
    "been", "being", "it", "its", "this", "that", "these", "those", "you",
    "your", "we", "our", "they", "their", "can", "could", "may", "might",
    "must", "should", "would", "will", "do", "does", "did", "have", "has",
    "had", "after", "before", "up", "upon", "about", "also", "into", "than",
    "within", "employee", "employees", "every", "change",
}


class NLIModel(Protocol):
    def predict(self, sentences, *, batch_size: int, show_progress_bar: bool): ...


@dataclass(frozen=True)
class Evidence:
    text: str
    location: str
    retrieval_score: float
    contradiction: float
    entailment: float
    neutral: float
    relevance_score: float = 0.0


@dataclass(frozen=True)
class ClaimResult:
    claim: str
    verdict: str
    confidence: float
    tags: tuple[str, ...]
    reason: str
    evidence: tuple[Evidence, ...]
    suggested_correction: str | None = None


def load_nli_model():
    """Load cached weights locally, downloading only on the first use."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from sentence_transformers import CrossEncoder

    try:
        model_path = snapshot_download(MODEL_NAME, local_files_only=True)
    except LocalEntryNotFoundError:
        model_path = snapshot_download(MODEL_NAME)
    return CrossEncoder(model_path, max_length=256)


def _softmax(values: list[float]) -> tuple[float, float, float]:
    if len(values) != 3:
        raise ValueError(f"Expected three NLI labels, received {len(values)}.")
    if all(0.0 <= value <= 1.0 for value in values) and abs(sum(values) - 1.0) < 0.02:
        return values[0], values[1], values[2]
    peak = max(values)
    scaled = [exp(value - peak) for value in values]
    total = sum(scaled)
    return tuple(value / total for value in scaled)  # type: ignore[return-value]


def _prediction_rows(predictions, expected_rows: int) -> list[list[float]]:
    if hasattr(predictions, "tolist"):
        predictions = predictions.tolist()
    if (
        expected_rows == 1
        and len(predictions) == 3
        and all(isinstance(value, (int, float)) for value in predictions)
    ):
        predictions = [predictions]
    if len(predictions) != expected_rows:
        raise ValueError("The NLI model returned an unexpected number of predictions.")
    rows = []
    for row in predictions:
        if hasattr(row, "tolist"):
            row = row.tolist()
        rows.append([float(value) for value in row])
    return rows


def _has_negation(text: str) -> bool:
    normalized = re.sub(r"\bnot\s+only\b", "", text, flags=re.IGNORECASE)
    return bool(NEGATION_PATTERN.search(normalized))


def _diagnostic_terms(text: str) -> set[str]:
    words = re.findall(r"\d+(?:\.\d+)?|[a-zA-Z][a-zA-Z0-9'-]*", text.lower())
    return {
        normalize_token(word)
        for word in words
        if word not in DIAGNOSTIC_STOP_WORDS
    }


def _diagnostic_relevance(claim: str, sentence: str, index: BM25Index) -> float:
    overlap = _diagnostic_terms(claim) & _diagnostic_terms(sentence)
    return sum(index.inverse_document_frequency(term) for term in overlap)


def _diagnostic_sentence(
    claim: str,
    passage: str,
    index: BM25Index | None = None,
) -> str:
    """Use the most claim-specific sentence for mismatch tags and corrections."""
    sentences = split_sentences(passage)
    if len(sentences) < 2:
        return passage

    claim_terms = _diagnostic_terms(claim)
    def relevance(sentence: str) -> tuple[float, int, int]:
        overlap = claim_terms & _diagnostic_terms(sentence)
        if index is None:
            weighted_overlap = float(len(overlap))
        else:
            weighted_overlap = sum(index.inverse_document_frequency(term) for term in overlap)
        return weighted_overlap, len(overlap), -len(sentence)

    return max(sentences, key=relevance)


def _quantity_pairs(text: str) -> set[tuple[str, str]]:
    return {
        (number.replace(",", ""), unit.lower().rstrip("s"))
        for number, unit in QUANTITY_PATTERN.findall(text)
    }


def _quantity_phrase(number: str, unit: str) -> str:
    if number in {"1", "1.0"}:
        return f"{number} {unit}"
    plural = unit if unit == "percent" else f"{unit}s"
    return f"{number} {plural}"


def _mismatch_tags(claim: str, evidence: str) -> list[str]:
    tags: list[str] = []
    claim_dates = set(DATE_PATTERN.findall(claim))
    evidence_dates = set(DATE_PATTERN.findall(evidence))
    if claim_dates and not claim_dates.issubset(evidence_dates):
        tags.append("DATE_MISMATCH")

    claim_without_dates = DATE_PATTERN.sub(" ", claim)
    evidence_without_dates = DATE_PATTERN.sub(" ", evidence)
    claim_numbers = {number.replace(",", "") for number in NUMBER_PATTERN.findall(claim_without_dates)}
    evidence_numbers = {
        number.replace(",", "") for number in NUMBER_PATTERN.findall(evidence_without_dates)
    }
    if claim_numbers and not claim_numbers.issubset(evidence_numbers):
        tags.append("NUMBER_MISMATCH")

    claim_quantities = _quantity_pairs(claim)
    evidence_quantities = _quantity_pairs(evidence)
    if any(
        (number, unit) not in evidence_quantities
        and any(other_number == number for other_number, _ in evidence_quantities)
        for number, unit in claim_quantities
    ):
        tags.append("UNIT_MISMATCH")

    if _has_negation(claim) != _has_negation(evidence):
        tags.append("NEGATION_MISMATCH")
    return tags


def _choose_verdict(evidence: list[Evidence]) -> tuple[str, float, str, bool]:
    strong_entailment = [item for item in evidence if item.entailment >= 0.60]
    strong_contradiction = [item for item in evidence if item.contradiction >= 0.60]

    if strong_entailment and strong_contradiction:
        return (
            "needs_review",
            max(max(item.entailment, item.contradiction) for item in evidence),
            "Retrieved policy passages disagree about this claim.",
            True,
        )
    if strong_entailment:
        best = max(strong_entailment, key=lambda item: item.entailment)
        return "supported", best.entailment, "A retrieved passage supports this claim.", False
    if strong_contradiction:
        best = max(strong_contradiction, key=lambda item: item.contradiction)
        return "contradicted", best.contradiction, "A retrieved passage conflicts with this claim.", False

    best = max(evidence, key=lambda item: max(item.contradiction, item.entailment, item.neutral))
    if best.neutral >= 0.50:
        return "unsupported", best.neutral, "Retrieved text does not establish this claim.", False
    return "needs_review", max(best.contradiction, best.entailment), "The model did not reach a clear conclusion.", False


def _suggest_correction(claim: str, evidence_text: str, tags: list[str]) -> str | None:
    if "NUMBER_MISMATCH" not in tags and "UNIT_MISMATCH" not in tags:
        return None
    claim_quantities = _quantity_pairs(claim)
    evidence_quantities = _quantity_pairs(evidence_text)
    if len(claim_quantities) != 1 or len(evidence_quantities) != 1:
        return None

    claim_number, claim_unit = next(iter(claim_quantities))
    policy_number, policy_unit = next(iter(evidence_quantities))
    if (claim_number, claim_unit) == (policy_number, policy_unit):
        return None
    return (
        "Possible correction from the cited passage: change "
        f"“{_quantity_phrase(claim_number, claim_unit)}” to "
        f"“{_quantity_phrase(policy_number, policy_unit)}”. Confirm the surrounding policy scope."
    )


def check_claims(
    answer: str,
    index: BM25Index,
    model: NLIModel,
    *,
    top_k: int = 8,
    batch_size: int = 32,
) -> list[ClaimResult]:
    """Retrieve a few passages, compare their best sentences, and classify in one batch."""
    claims = split_sentences(answer)
    hits_by_claim: list[list[SearchHit]] = [
        index.search(claim, limit=top_k) for claim in claims
    ]
    candidates_by_claim: list[list[tuple[SearchHit, str, int, float]]] = []
    pairs: list[tuple[str, str]] = []
    for claim, hits in zip(claims, hits_by_claim):
        candidates: list[tuple[SearchHit, str, int, float]] = []
        seen_sentences: set[tuple[str, str]] = set()
        relevance_floor = hits[0].score * 0.60 if hits else 0.0
        for hit in hits:
            if hit.score < relevance_floor:
                continue
            sentence = _diagnostic_sentence(claim, hit.passage.text, index)
            relevance_score = _diagnostic_relevance(claim, sentence, index)
            if relevance_score <= 0:
                continue
            key = (hit.passage.location, sentence.casefold())
            if key in seen_sentences:
                continue
            seen_sentences.add(key)
            overlap_count = len(_diagnostic_terms(claim) & _diagnostic_terms(sentence))
            candidates.append((hit, sentence, overlap_count, relevance_score))
            # This MiniLM model can be directional on permission and negation
            # language, so score both premise/hypothesis orderings.
            pairs.extend(((sentence, claim), (claim, sentence)))
        candidates_by_claim.append(candidates)

    if not pairs:
        return [
            ClaimResult(
                claim=claim,
                verdict="not_found",
                confidence=0.0,
                tags=("NO_POLICY_MATCH",),
                reason="No policy passages matched the claim's key terms.",
                evidence=(),
            )
            for claim in claims
        ]

    raw_predictions = model.predict(
        pairs,
        batch_size=batch_size,
        show_progress_bar=False,
    )
    prediction_rows = _prediction_rows(raw_predictions, len(pairs))

    results: list[ClaimResult] = []
    prediction_offset = 0
    for claim, candidates in zip(claims, candidates_by_claim):
        if not candidates:
            results.append(
                ClaimResult(
                    claim=claim,
                    verdict="not_found",
                    confidence=0.0,
                    tags=("NO_POLICY_MATCH",),
                    reason="No policy passages matched the claim's key terms.",
                    evidence=(),
                )
            )
            continue

        directional_evidence: list[Evidence] = []
        display_evidence: list[Evidence] = []
        for hit, sentence, overlap_count, relevance_score in candidates:
            forward_scores = _softmax(prediction_rows[prediction_offset])
            reverse_scores = _softmax(prediction_rows[prediction_offset + 1])
            prediction_offset += 2
            forward = Evidence(
                text=sentence,
                location=hit.passage.location,
                retrieval_score=hit.score,
                contradiction=forward_scores[0],
                entailment=forward_scores[1],
                neutral=forward_scores[2],
                relevance_score=relevance_score,
            )
            sentence_evidence = [forward]
            directional_evidence.append(forward)

            # Reverse-order contradiction scores help with policy prohibitions,
            # but are noisy when the passage shares only one generic term.
            if overlap_count >= 2:
                reverse = Evidence(
                    text=sentence,
                    location=hit.passage.location,
                    retrieval_score=hit.score,
                    contradiction=reverse_scores[0],
                    entailment=reverse_scores[1],
                    neutral=reverse_scores[2],
                    relevance_score=relevance_score,
                )
                sentence_evidence.append(reverse)
                directional_evidence.append(reverse)

            display_evidence.append(
                max(
                    sentence_evidence,
                    key=lambda item: max(item.contradiction, item.entailment),
                )
            )

        verdict, confidence, reason, conflict = _choose_verdict(directional_evidence)
        if verdict == "supported":
            best_evidence = max(
                display_evidence,
                key=lambda item: (item.entailment, item.retrieval_score),
            )
        elif verdict == "contradicted":
            best_evidence = max(
                display_evidence,
                key=lambda item: (item.contradiction, item.retrieval_score),
            )
        elif verdict == "unsupported":
            best_evidence = max(
                display_evidence,
                key=lambda item: (
                    item.relevance_score,
                    item.neutral,
                    item.retrieval_score,
                ),
            )
        else:
            best_evidence = max(
                display_evidence,
                key=lambda item: (
                    max(item.entailment, item.contradiction),
                    item.retrieval_score,
                ),
            )
        diagnostic_text = _diagnostic_sentence(claim, best_evidence.text, index)
        tags = (
            _mismatch_tags(claim, diagnostic_text)
            if verdict != "unsupported"
            and max(best_evidence.entailment, best_evidence.contradiction) >= 0.35
            else []
        )
        if verdict == "supported" and any(tag.endswith("_MISMATCH") for tag in tags):
            verdict = "needs_review"
            reason = "The model found support, but a number, date, unit, or negation check disagrees."
            tags.append("MODEL_RULE_DISAGREEMENT")
        if conflict:
            tags.append("CONFLICTING_POLICY_PASSAGES")
        if verdict == "contradicted" and not tags:
            tags.append("POLICY_CONTRADICTION")
        if verdict == "unsupported" and not tags:
            tags.append("NO_SUPPORTING_EVIDENCE")

        correction = (
            _suggest_correction(claim, diagnostic_text, tags)
            if verdict == "contradicted"
            else None
        )
        if correction:
            tags.append("POSSIBLE_CORRECTION")

        if verdict == "supported":
            evidence_priority = lambda item: (item.entailment, item.retrieval_score)
        elif verdict == "contradicted":
            evidence_priority = lambda item: (item.contradiction, item.retrieval_score)
        elif verdict == "unsupported":
            evidence_priority = lambda item: (
                item.relevance_score,
                item.neutral,
                item.retrieval_score,
            )
        else:
            evidence_priority = lambda item: (
                max(item.entailment, item.contradiction),
                item.retrieval_score,
            )
        display_evidence.sort(key=evidence_priority, reverse=True)
        results.append(
            ClaimResult(
                claim=claim,
                verdict=verdict,
                confidence=confidence,
                tags=tuple(dict.fromkeys(tags)),
                reason=reason,
                evidence=tuple(display_evidence[:3]),
                suggested_correction=correction,
            )
        )

    return results
