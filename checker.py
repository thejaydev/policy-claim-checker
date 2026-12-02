"""A small, explainable policy-claim checker based on word overlap."""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


SUPPORTED_THRESHOLD = 0.75
UNCERTAIN_THRESHOLD = 0.40

# Negation words stay in the token set because they can reverse a policy claim.
NEGATION_WORDS = {"no", "not", "never", "without", "neither", "nor"}
NUMBER_UNITS = {
    "day", "days", "week", "weeks", "month", "months", "year", "years",
    "hour", "hours", "minute", "minutes", "percent", "dollar", "dollars",
}
STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "while", "for", "of",
    "to", "from", "with", "in", "on", "at", "by", "as", "is", "are", "was",
    "were", "be", "been", "being", "it", "its", "this", "that", "these",
    "those", "you", "your", "we", "our", "they", "their", "he", "she", "who",
    "which", "what", "can", "could", "may", "might", "must", "should",
    "would", "will", "do", "does", "did", "have", "has", "had", "after",
    "before", "up", "upon", "about", "also", "into", "than",
}


@dataclass(frozen=True)
class ClaimVerdict:
    claim: str
    verdict: str
    score: float
    evidence: str
    reason: str


def split_sentences(text: str) -> list[str]:
    """Split on sentence-ending punctuation or line breaks."""
    return [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+|\n+", text.strip())
        if part.strip()
    ]


def _tokens(text: str) -> set[str]:
    """Return useful words and numbers, preserving negation."""
    normalized = text.lower().replace("n't", " not")
    words = re.findall(r"\d+(?:\.\d+)?|[a-z]+", normalized)
    return {
        word for word in words
        if word not in STOP_WORDS or word in NEGATION_WORDS or word.isdigit()
    }


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\b\d+(?:\.\d+)?\b", text))


def _number_units(text: str) -> set[tuple[str, str]]:
    words = re.findall(r"\d+(?:\.\d+)?|[a-z]+", text.lower())
    return {
        (word, words[index + 1])
        for index, word in enumerate(words[:-1])
        if word[0].isdigit() and words[index + 1] in NUMBER_UNITS
    }


def _negation(text: str) -> bool:
    return bool(_tokens(text) & NEGATION_WORDS)


def check_answer(reference: str, answer: str) -> list[ClaimVerdict]:
    """Check each answer sentence against the closest reference sentence.

    The score is claim-word coverage, not a probability. A high score is
    considered support only when the claim's numbers and negation also match.
    """
    reference_sentences = split_sentences(reference)
    claims = split_sentences(answer)
    results: list[ClaimVerdict] = []

    for claim in claims:
        claim_tokens = _tokens(claim)
        if not reference_sentences:
            results.append(ClaimVerdict(
                claim, "not_found", 0.0, "",
                "The reference contains no sentences to compare against.",
            ))
            continue
        if not claim_tokens:
            results.append(ClaimVerdict(
                claim, "uncertain", 0.0, reference_sentences[0],
                "The claim has no meaningful words to compare.",
            ))
            continue

        best_evidence = reference_sentences[0]
        best_score = -1.0
        for sentence in reference_sentences:
            evidence_tokens = _tokens(sentence)
            score = len(claim_tokens & evidence_tokens) / len(claim_tokens)
            if score > best_score:
                best_evidence, best_score = sentence, score

        number_match = (
            _numbers(claim).issubset(_numbers(best_evidence))
            and _number_units(claim).issubset(_number_units(best_evidence))
        )
        negation_match = _negation(claim) == _negation(best_evidence)

        if best_score >= SUPPORTED_THRESHOLD and number_match and negation_match:
            verdict = "supported"
            reason = (
                "Most meaningful claim words appear in the policy sentence; "
                "numbers and negation match."
            )
        elif best_score >= UNCERTAIN_THRESHOLD:
            verdict = "uncertain"
            if not number_match:
                reason = "The closest sentence is similar, but a claim number is absent from it."
            elif not negation_match:
                reason = "The closest sentence is similar, but its negation does not match the claim."
            else:
                reason = "Some claim words overlap, but the match is too weak to call supported."
        else:
            verdict = "not_found"
            reason = "The policy does not contain enough matching words to support this claim."

        results.append(ClaimVerdict(
            claim=claim,
            verdict=verdict,
            score=round(best_score, 2),
            evidence=best_evidence,
            reason=reason,
        ))

    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check answer claims against a policy text using word overlap."
    )
    parser.add_argument("--reference", required=True, help="Path to the policy text file")
    parser.add_argument("--answer", required=True, help="Path to the AI answer text file")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    args = parser.parse_args(argv)

    try:
        reference = Path(args.reference).read_text(encoding="utf-8")
        answer = Path(args.answer).read_text(encoding="utf-8")
    except OSError as exc:
        parser.error(str(exc))

    results = check_answer(reference, answer)
    if args.json:
        print(json.dumps([asdict(item) for item in results], indent=2))
        return 0

    if not results:
        print("No claims found in the answer.")
        return 0
    for item in results:
        print(f"[{item.verdict.upper()}] word coverage: {item.score:.2f}")
        print(f"  Claim:    {item.claim}")
        print(f"  Evidence: {item.evidence or '(none)'}")
        print(f"  Why:      {item.reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
