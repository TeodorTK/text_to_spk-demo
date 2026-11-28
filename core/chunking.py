"""Sentence splitting and size-aware chunking (used by both the LLM and the TTS)."""
from __future__ import annotations

import re

# Abbreviations after which a period does NOT end a sentence.
_ABBREVIATIONS = {
    "dr", "prof", "conf", "acad", "ing", "sf", "st", "nr", "art", "alin", "lit",
    "etc", "ex", "cca", "sec", "vol", "ed", "trad", "fig", "tab", "pag", "p", "pp",
    "mr", "mrs", "ms", "jr", "sr", "vs", "e.g", "i.e", "cf", "approx", "no",
}

_SENTENCE_END = re.compile(r"(?<=[.!?…])[\"')\]]*\s+")


def split_sentences(text: str) -> list[str]:
    """A pragmatic sentence splitter that respects common abbreviations."""
    pieces = _SENTENCE_END.split(text)
    sentences: list[str] = []
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        if sentences:
            prev = sentences[-1]
            last_word = re.split(r"[\s(]", prev.rstrip("."))[-1].lower()
            # "Dr." / "nr." / a single initial ("A.") glue to the next piece
            if last_word in _ABBREVIATIONS or re.fullmatch(r"[a-zA-ZĂÂÎȘȚăâîșț]", last_word):
                sentences[-1] = f"{prev} {piece}"
                continue
        sentences.append(piece)
    return sentences


def chunk_text(text: str, max_chars: int, *, min_chars: int = 0) -> list[str]:
    """
    Split `text` into chunks of at most `max_chars`, preferring paragraph
    boundaries, then sentence boundaries, then a hard cut.
    """
    if len(text) <= max_chars:
        return [text] if text.strip() else []

    chunks: list[str] = []
    buf = ""

    def flush() -> None:
        nonlocal buf
        if buf.strip():
            chunks.append(buf.strip())
        buf = ""

    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(buf) + len(paragraph) + 2 <= max_chars:
            buf = f"{buf}\n\n{paragraph}" if buf else paragraph
            continue
        flush()
        if len(paragraph) <= max_chars:
            buf = paragraph
            continue
        # Paragraph alone is too big -> fall back to sentences
        for sentence in split_sentences(paragraph):
            while len(sentence) > max_chars:  # pathological single sentence
                cut = sentence.rfind(" ", 0, max_chars) or max_chars
                chunks.append(sentence[:cut].strip())
                sentence = sentence[cut:].lstrip()
            if len(buf) + len(sentence) + 1 <= max_chars:
                buf = f"{buf} {sentence}" if buf else sentence
            else:
                flush()
                buf = sentence
    flush()

    # Merge a tiny trailing chunk back into its predecessor, but never past
    # `max_chars` - that ceiling is a hard limit for the speech service.
    while (
        min_chars
        and len(chunks) > 1
        and len(chunks[-1]) < min_chars
        and len(chunks[-2]) + len(chunks[-1]) + 2 <= max_chars
    ):
        tail = chunks.pop()
        chunks[-1] = f"{chunks[-1]}\n\n{tail}"
    return chunks


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 characters per token for Latin scripts)."""
    return max(1, len(text) // 4)


def estimate_speech_minutes(text: str, wpm: int = 150) -> float:
    words = len(re.findall(r"\S+", text))
    return words / wpm
