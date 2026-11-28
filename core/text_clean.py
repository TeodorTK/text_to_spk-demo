"""
Turning raw PDF text into something that reads well out loud.

The cleaning pipeline, in order:

1.  Unicode normalisation + Romanian diacritic repair (ş/ţ with cedilla -> ș/ț
    with comma below), ligature expansion, quote/dash normalisation.
2.  Detection and removal of running headers and footers (lines that repeat on
    many pages) and of standalone page numbers.
3.  Removal of the footnote block at the bottom of a page.
4.  Removal of the bibliography / references section at the end of the document.
5.  Removal of in-text citation noise: [12], [Ionescu 2004: 77], (cf. Smith,
    2001, p. 12), superscript footnote markers, "ibid.", "op. cit.", ...
6.  De-hyphenation of words broken across lines, paragraph re-flow and
    whitespace collapsing.

Every step records what it did in a `CleanReport`, so the UI can show the user
exactly what was thrown away.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

# --------------------------------------------------------------------------- #
#  1. Character-level normalisation
# --------------------------------------------------------------------------- #

# Romanian is officially written with comma-below s/t (U+0219/U+021B). Many PDFs
# (and older fonts) encode the Turkish cedilla variants instead; screen readers
# and TTS engines pronounce both, but normalising keeps the text consistent.
_DIACRITIC_FIXES = {
    "ş": "ș", "Ş": "Ș",   # ş Ş  cedilla -> comma below
    "ţ": "ț", "Ţ": "Ț",   # ţ Ţ
    "ș": "ș", "Ș": "Ș",   # already correct, kept for completeness
    "ț": "ț", "Ț": "Ț",
}

_LIGATURES = {
    "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi",
    "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st", "œ": "oe",
    "Œ": "OE", "æ": "ae", "Æ": "AE",
}

_PUNCT_FIXES = {
    "‘": "'", "’": "'", "‚": ",", "‛": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"',
    "‹": "'", "›": "'", "«": '"', "»": '"',
    "–": " - ", "—": " - ", "−": "-",
    "…": "...", " ": " ", " ": " ", " ": " ",
    "­": "",            # soft hyphen
    "​": "", "‌": "", "‍": "", "﻿": "",
}

# Superscript digits are almost always footnote markers in academic PDFs.
_SUPERSCRIPTS = "¹²³⁰⁴⁵⁶⁷⁸⁹"


def normalize_characters(text: str) -> str:
    """NFC-normalise and repair the characters that break Romanian TTS."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Compose combining marks first: "s" + U+0326 (comma below) -> "ș"
    text = unicodedata.normalize("NFC", text)
    for src, dst in _LIGATURES.items():
        text = text.replace(src, dst)
    for src, dst in _DIACRITIC_FIXES.items():
        text = text.replace(src, dst)
    for src, dst in _PUNCT_FIXES.items():
        text = text.replace(src, dst)
    text = text.translate({ord(c): None for c in _SUPERSCRIPTS})
    return text


# --------------------------------------------------------------------------- #
#  2. Running headers / footers / page numbers
# --------------------------------------------------------------------------- #

_PAGE_NUMBER_RE = re.compile(
    r"^\s*(?:[-–—|\[\(]?\s*)?(?:pag(?:ina)?\.?|p\.?|page)?\s*"
    r"(?:\d{1,4}|[ivxlcdm]{1,7})\s*(?:\s*[/dinof]{1,3}\s*\d{1,4})?"
    r"(?:\s*[-–—|\]\)])?\s*$",
    re.IGNORECASE,
)


def _fingerprint(line: str) -> str:
    """Normalise a line so that 'Chapter 3 | 41' and 'Chapter 3 | 42' match."""
    line = re.sub(r"\d+", "#", line.strip().lower())
    return re.sub(r"\s+", " ", line)


def _find_repeating_lines(pages: list[str], zone: int = 3) -> set[str]:
    """Fingerprints of lines that appear in the top/bottom `zone` lines of many pages."""
    if len(pages) < 4:
        return set()
    counter: Counter[str] = Counter()
    for page in pages:
        lines = [ln for ln in page.split("\n") if ln.strip()]
        candidates = lines[:zone] + lines[-zone:]
        for ln in set(candidates):
            fp = _fingerprint(ln)
            if 3 <= len(fp) <= 120:
                counter[fp] += 1
    threshold = max(3, int(len(pages) * 0.35))
    return {fp for fp, n in counter.items() if n >= threshold}


# --------------------------------------------------------------------------- #
#  3. Footnote blocks
# --------------------------------------------------------------------------- #

_FOOTNOTE_LINE_RE = re.compile(r"^\s*(?:\[\d{1,3}\]|\(\d{1,3}\)|\d{1,3}[\.\)]?)\s+\S")
_RULE_LINE_RE = re.compile(r"^\s*[_\-–—\*\.]{4,}\s*$")


def _strip_footnotes(page: str) -> tuple[str, int]:
    """
    Drop the footnote block at the bottom of a page.

    Two signals are used: a horizontal rule made of underscores/dashes (the
    classic Word footnote separator), and a trailing run of lines that start
    with a small number followed by text.
    """
    lines = page.split("\n")
    removed = 0

    # (a) everything after a separator rule in the last third of the page
    for i in range(len(lines) - 1, max(len(lines) * 2 // 3 - 1, 0), -1):
        if _RULE_LINE_RE.match(lines[i]) and i < len(lines) - 1:
            removed += len(lines) - i
            lines = lines[:i]
            break

    # (b) a trailing run of numbered short lines
    end = len(lines)
    start = end
    while start > 0:
        ln = lines[start - 1]
        if not ln.strip():
            start -= 1
            continue
        if _FOOTNOTE_LINE_RE.match(ln) and len(ln.strip()) < 400:
            start -= 1
            continue
        break
    # Only treat it as a footnote block if it is a *block* (2+ numbered lines)
    numbered = sum(1 for ln in lines[start:end] if _FOOTNOTE_LINE_RE.match(ln))
    if numbered >= 2:
        removed += end - start
        lines = lines[:start]

    return "\n".join(lines), removed


# --------------------------------------------------------------------------- #
#  4. Bibliography / references section
# --------------------------------------------------------------------------- #

_REFERENCE_HEADINGS = [
    # Romanian
    "bibliografie", "referinte bibliografice", "referinte", "note bibliografice",
    "lista lucrarilor citate", "surse bibliografice", "webografie",
    # English / French / German / Spanish / Italian
    "references", "reference list", "bibliography", "works cited", "further reading",
    "bibliographie", "literaturverzeichnis", "bibliografia", "bibliografía",
]


def _deaccent_aligned(text: str) -> str:
    """Strip accents while keeping a 1:1 character mapping with `text`.

    Index alignment matters here: the offset found in the de-accented copy is
    used to slice the *original* string.
    """
    out: list[str] = []
    for ch in text:
        decomposed = unicodedata.normalize("NFKD", ch)
        base = "".join(c for c in decomposed if not unicodedata.combining(c))
        out.append(base if len(base) == 1 else ch)
    return "".join(out)


def _strip_reference_section(text: str) -> tuple[str, str | None]:
    """Cut a trailing bibliography. Only searched for in the last 40% of the text."""
    flat = _deaccent_aligned(text.lower())
    window_start = int(len(text) * 0.6)

    best: tuple[int, str] | None = None
    for heading in _REFERENCE_HEADINGS:
        pattern = re.compile(rf"(?m)^[\s\d\.\)]*{re.escape(heading)}\s*:?\s*$")
        for m in pattern.finditer(flat, window_start):
            if best is None or m.start() < best[0]:
                best = (m.start(), heading)
    if best is None:
        return text, None
    cut_at, heading = best
    # Safety net: never delete more than 45% of the document.
    if (len(text) - cut_at) / max(len(text), 1) > 0.45:
        return text, None
    return text[:cut_at].rstrip(), heading


# --------------------------------------------------------------------------- #
#  5. In-text citation noise
# --------------------------------------------------------------------------- #

_CITATION_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    # [12]  [12, 14]  [12-15]  [Ionescu 2004]  [ibid.]
    ("bracket citations", re.compile(r"\[[^\[\]\n]{0,60}?\]"), ""),
    # (Ionescu, 2004)  (cf. Smith 2001, p. 12)  (vezi supra, nota 4)
    (
        "parenthetical citations",
        re.compile(
            r"\((?:(?:cf\.|vezi|see|apud|conform|cf|ibidem|ibid\.?|op\.\s?cit\.?|loc\.\s?cit\.?)[^()]{0,80}"
            r"|[^()]{0,60}?\b(?:1[0-9]{3}|20[0-9]{2})[a-z]?(?:\s*[:,]\s*(?:p{1,2}\.?\s*)?[\dIVXivx\-–,\s]{1,20})?)\)",
            re.IGNORECASE,
        ),
        "",
    ),
    # Trailing "p. 25" / "pp. 25-30" / "nota 4" left behind by the above
    ("page references", re.compile(r"(?<![A-Za-zĂÂÎȘȚăâîșț])p{1,2}\.\s?\d{1,4}(\s?[-–]\s?\d{1,4})?", re.IGNORECASE), ""),
    # Latin scholarly abbreviations that sound wrong when read aloud
    ("scholarly abbreviations", re.compile(r"\b(?:ibidem|ibid\.|op\.\s?cit\.|loc\.\s?cit\.|et\s?al\.|idem)\b,?", re.IGNORECASE), ""),
    # URLs and DOIs
    ("urls", re.compile(r"(?:https?://|www\.)\S+|doi:\s?\S+", re.IGNORECASE), ""),
]


def _strip_citations(text: str) -> tuple[str, dict[str, int]]:
    stats: dict[str, int] = {}
    for name, pattern, repl in _CITATION_PATTERNS:
        text, n = pattern.subn(repl, text)
        if n:
            stats[name] = n
    # tidy the punctuation left behind, e.g. "the idea , which" -> "the idea, which"
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text, stats


# --------------------------------------------------------------------------- #
#  6. Reflow
# --------------------------------------------------------------------------- #

def _dehyphenate(text: str) -> str:
    """Join a word broken across lines: 'pro-\nblemă' -> 'problemă'.

    Only a lowercase continuation is joined, so genuine compounds at a line
    break ('nord-\nVest') and dashes used as punctuation survive.
    """
    # (a) hyphen at the end of a visual line
    text = re.sub(r"(\w)[-‐‑]\n[ \t]*([a-zăâîșțáéíóúüöäß])", r"\1\2", text)
    # (b) the same break after the extractor has already joined the lines:
    #     "consuma- tor". A dash used as punctuation is spaced on both sides
    #     (" - "), so requiring no space before the hyphen keeps it safe.
    return re.sub(r"(\w{2})[-‐‑] ([a-zăâîșțáéíóúüöäß]{2})", r"\1\2", text)


_HEADING_KEYWORDS = re.compile(
    r"^(?:capitolul|capitol|partea|sectiunea|secțiunea|subcapitolul|anexa|introducere|concluzii"
    r"|chapter|part|section|unit|lecture|appendix|introduction|conclusion"
    r"|chapitre|kapitel|capitolo|capitulo|§)\b",
    re.IGNORECASE,
)
_NUMBERED_HEADING = re.compile(r"^(?:[IVXLCDM]{1,6}\.|\d{1,2}(?:\.\d{1,2}){0,3}\.?)\s+\S")


def _is_heading(line: str) -> bool:
    """A visual heading: short, no terminal punctuation, numbered or keyworded."""
    line = line.strip()
    if not (3 <= len(line) <= 90):
        return False
    if line.endswith((",", ";", ":")):
        return False
    if _HEADING_KEYWORDS.match(line) or _NUMBERED_HEADING.match(line):
        return True
    # ALL CAPS lines (allowing digits and punctuation) are headings too
    letters = [c for c in line if c.isalpha()]
    return bool(letters) and all(c.isupper() for c in letters) and not line.endswith(".")


def _reflow_paragraphs(text: str) -> str:
    """
    PDF extraction returns one line per visual line. Join the lines that belong
    to the same paragraph, keep a blank line between paragraphs, and keep every
    heading on a paragraph of its own - the summariser uses those headings to
    follow the document's own chapter order.
    """
    out_paragraphs: list[str] = []
    for block in re.split(r"\n\s*\n+", text):
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        buf = ""
        for ln in lines:
            if _is_heading(ln):
                if buf:
                    out_paragraphs.append(buf)
                out_paragraphs.append(ln)
                buf = ""
                continue
            buf = f"{buf} {ln}" if buf else ln
        if buf:
            out_paragraphs.append(buf)
    text = "\n\n".join(p.strip() for p in out_paragraphs if p.strip())
    return re.sub(r"\n{3,}", "\n\n", text)


# --------------------------------------------------------------------------- #
#  Public API
# --------------------------------------------------------------------------- #

@dataclass
class CleanReport:
    removed_header_footer_lines: int = 0
    removed_page_numbers: int = 0
    removed_footnote_lines: int = 0
    reference_section_cut: str | None = None
    citation_stats: dict[str, int] = field(default_factory=dict)
    chars_before: int = 0
    chars_after: int = 0

    def as_bullets(self) -> list[str]:
        out = []
        if self.removed_header_footer_lines:
            out.append(f"{self.removed_header_footer_lines} running header/footer lines removed")
        if self.removed_page_numbers:
            out.append(f"{self.removed_page_numbers} page numbers removed")
        if self.removed_footnote_lines:
            out.append(f"{self.removed_footnote_lines} footnote lines removed")
        if self.reference_section_cut:
            out.append(f"bibliography section cut at heading “{self.reference_section_cut}”")
        for name, n in self.citation_stats.items():
            out.append(f"{n} {name} removed")
        shrink = self.chars_before - self.chars_after
        if shrink > 0 and self.chars_before:
            out.append(f"{shrink:,} characters of clutter in total ({shrink / self.chars_before:.0%})")
        return out or ["nothing to clean - the text was already tidy"]


def clean_pages(
    pages: list[str],
    *,
    remove_headers: bool = True,
    remove_footnotes: bool = True,
    remove_citations: bool = True,
    remove_references: bool = True,
) -> tuple[str, CleanReport]:
    """Run the whole pipeline over a list of page texts and return clean prose."""
    report = CleanReport()
    pages = [normalize_characters(p) for p in pages]
    report.chars_before = sum(len(p) for p in pages)

    repeating = _find_repeating_lines(pages) if remove_headers else set()

    cleaned_pages: list[str] = []
    for page in pages:
        if remove_footnotes:
            page, n_removed = _strip_footnotes(page)
            report.removed_footnote_lines += n_removed

        kept: list[str] = []
        lines = page.split("\n")
        for idx, ln in enumerate(lines):
            stripped = ln.strip()
            if not stripped:
                kept.append("")
                continue
            near_edge = idx < 3 or idx >= len(lines) - 3
            if remove_headers and near_edge:
                if _PAGE_NUMBER_RE.match(stripped):
                    report.removed_page_numbers += 1
                    continue
                if _fingerprint(stripped) in repeating:
                    report.removed_header_footer_lines += 1
                    continue
            kept.append(ln)
        cleaned_pages.append("\n".join(kept))

    text = "\n\n".join(cleaned_pages)
    text = _dehyphenate(text)

    if remove_references:
        text, heading = _strip_reference_section(text)
        report.reference_section_cut = heading

    if remove_citations:
        text, stats = _strip_citations(text)
        report.citation_stats = stats

    text = _reflow_paragraphs(text)
    report.chars_after = len(text)
    return text, report


def clean_raw_text(text: str, **kwargs) -> tuple[str, CleanReport]:
    """Same pipeline for pasted text (treated as a single page)."""
    return clean_pages([text], remove_headers=False, **{k: v for k, v in kwargs.items() if k != "remove_headers"})
