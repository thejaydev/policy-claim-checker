"""Policy chunking and an in-memory inverted BM25 index."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass


TOKEN_PATTERN = re.compile(r"\d+(?:\.\d+)?|[a-zA-Z][a-zA-Z0-9'-]*")
HEADING_PATTERN = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")


def split_sentences(text: str) -> list[str]:
    """Small dependency-free sentence splitter shared by the v2 pipeline."""
    return [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+|\n+", text.strip())
        if part.strip()
    ]


@dataclass(frozen=True)
class Passage:
    text: str
    location: str
    search_context: str = ""


@dataclass(frozen=True)
class SearchHit:
    passage: Passage
    score: float


def normalize_token(token: str) -> str:
    """Normalize simple English plurals so singular and plural queries match."""
    if len(token) > 4 and token.endswith("ies"):
        return f"{token[:-3]}y"
    if (
        len(token) > 4
        and token.endswith("s")
        and not token.endswith(("ss", "us", "is"))
    ):
        return token[:-1]
    return token


def _tokens(text: str) -> list[str]:
    return [normalize_token(token.lower()) for token in TOKEN_PATTERN.findall(text)]


def _block_chunks(block: str, max_words: int) -> list[str]:
    sentences = split_sentences(block)
    if not sentences:
        sentences = [block.strip()]

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    def flush() -> None:
        nonlocal current, current_words
        if current:
            chunks.append(" ".join(current))
            current = []
            current_words = 0

    for sentence in sentences:
        words = sentence.split()
        if len(words) > max_words:
            flush()
            stride = max(1, max_words - 30)
            for start in range(0, len(words), stride):
                part = " ".join(words[start : start + max_words])
                if part:
                    chunks.append(part)
            continue

        if current and current_words + len(words) > max_words:
            previous = current[-1]
            flush()
            if len(previous.split()) <= 35:
                current = [previous]
                current_words = len(previous.split())

        current.append(sentence)
        current_words += len(words)

    flush()
    return chunks


def chunk_policy_text(
    text: str,
    source_name: str,
    *,
    page_number: int | None = None,
    max_words: int = 120,
) -> list[Passage]:
    """Split policy text into overlapping passages with section/page labels."""
    section = ""
    blocks: list[tuple[str, str]] = []
    current_lines: list[str] = []

    def flush_block() -> None:
        nonlocal current_lines
        block = " ".join(line.strip() for line in current_lines if line.strip())
        if block:
            blocks.append((block, section))
        current_lines = []

    for line in text.splitlines():
        heading = HEADING_PATTERN.match(line) if page_number is None else None
        if heading:
            flush_block()
            section = heading.group(1).strip()
        elif line.strip():
            current_lines.append(line.strip())
        else:
            flush_block()
    flush_block()

    passages: list[Passage] = []
    for block, block_section in blocks:
        location_parts = [source_name]
        if page_number is not None:
            location_parts.append(f"page {page_number}")
        if block_section:
            location_parts.append(block_section)
        location = ", ".join(location_parts)
        passages.extend(
            Passage(chunk, location, block_section)
            for chunk in _block_chunks(block, max_words)
            if _tokens(chunk)
        )
    return passages


class BM25Index:
    """A compact inverted index; a query visits matching token postings only."""

    def __init__(self, passages: list[Passage], *, k1: float = 1.5, b: float = 0.75):
        self.passages = passages
        self.k1 = k1
        self.b = b
        self.postings: dict[str, dict[int, int]] = defaultdict(dict)
        self.document_lengths: list[int] = []

        for document_id, passage in enumerate(passages):
            terms = Counter(_tokens(f"{passage.search_context} {passage.text}"))
            self.document_lengths.append(sum(terms.values()))
            for term, frequency in terms.items():
                self.postings[term][document_id] = frequency

        self.document_count = len(passages)
        total_length = sum(self.document_lengths)
        self.average_length = total_length / self.document_count if self.document_count else 0.0

    def inverse_document_frequency(self, term: str) -> float:
        document_frequency = len(self.postings.get(term, {}))
        if not document_frequency:
            return 0.0
        return math.log(
            1.0
            + (self.document_count - document_frequency + 0.5)
            / (document_frequency + 0.5)
        )

    def search(self, query: str, *, limit: int = 5) -> list[SearchHit]:
        if not self.document_count or limit <= 0:
            return []

        query_terms = Counter(_tokens(query))
        scores: dict[int, float] = defaultdict(float)
        for term, query_frequency in query_terms.items():
            posting = self.postings.get(term)
            if not posting:
                continue

            inverse_frequency = self.inverse_document_frequency(term)
            query_weight = 1.0 + math.log(query_frequency)
            for document_id, term_frequency in posting.items():
                length = self.document_lengths[document_id]
                denominator = term_frequency + self.k1 * (
                    1.0 - self.b + self.b * length / max(self.average_length, 1.0)
                )
                scores[document_id] += (
                    inverse_frequency
                    * query_weight
                    * term_frequency
                    * (self.k1 + 1.0)
                    / denominator
                )

        best = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:limit]
        return [SearchHit(self.passages[index], score) for index, score in best]
