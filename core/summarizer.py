"""
The summarisation engine.

Why it is built in several passes rather than "send the PDF, ask for a summary":

*  A single request cannot produce a 45-minute lecture - the output token cap,
   not the context window, is the binding constraint. Generating the guide
   section by section removes that ceiling and keeps every section dense.
*  Planning first guarantees the guide follows the document's own chapter order
   and that nothing important is silently dropped in the middle.
*  The user asks for an audio *duration*. That becomes a word budget, the budget
   is divided across the planned sections according to how much each one
   matters, every prompt carries its own quota, and a final fit pass measures
   the result and resizes whatever drifted. That is what makes the finished MP3
   land on the requested length instead of wherever the model happened to stop.

The full source document is sent as a cacheable system block, so every section is
written with the whole document in view while the prompt cache keeps that from
being paid for over and over. Very long documents (beyond
`config.MAX_CHARS_PER_REQUEST`) are processed in sequential "volumes", each with
its own outline, chained by a short recap.
"""
from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from typing import Callable

import config
from core import prompts
from core.chunking import chunk_text
from core.llm import LLMError, SystemBlock

logger = logging.getLogger(__name__)

ProgressFn = Callable[[float, str], None]

# How many measure-and-resize rounds the fit pass may run.
FIT_MAX_ROUNDS = 2
# Pieces that miss their quota by more than this are candidates for a rewrite.
FIT_PIECE_TOLERANCE = 0.12
# At most this many pieces are rewritten per round, worst offenders first.
FIT_MAX_PIECES_PER_ROUND = 4


def _noop(fraction: float, message: str) -> None:  # pragma: no cover
    pass


def count_words(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


# --------------------------------------------------------------------------- #
#  Result types
# --------------------------------------------------------------------------- #
@dataclass
class Section:
    title: str
    body: str
    quota: int = 0
    volume: int = 0

    @property
    def words(self) -> int:
        return count_words(self.body)


@dataclass
class StudyGuide:
    title: str
    kind: str
    language: str
    overview: str
    intro: str = ""
    sections: list[Section] = field(default_factory=list)
    conclusion: str = ""
    budget: config.WordBudget | None = None
    intro_quota: int = 0
    conclusion_quota: int = 0

    # -- rendering ----------------------------------------------------------
    def as_speech(self, announce_titles: bool = False) -> str:
        """The exact text handed to the TTS engine: narration only."""
        parts: list[str] = []
        if self.intro:
            parts.append(self.intro.strip())
        for section in self.sections:
            if announce_titles:
                parts.append(f"{section.title.strip().rstrip('.')}.")
            parts.append(section.body.strip())
        if self.conclusion:
            parts.append(self.conclusion.strip())
        return "\n\n".join(p for p in parts if p)

    def as_markdown(self) -> str:
        """A readable version for the screen and for the .md download."""
        out = [f"# {self.title}", ""]
        if self.overview:
            out += [f"*{self.overview.strip()}*", ""]
        if self.budget:
            out += [
                f"*Target: {self.budget.target_minutes:g} minutes · "
                f"{self.word_count:,} words · "
                f"≈ {self.estimated_minutes:.1f} minutes of narration*",
                "",
            ]
        if self.intro:
            out += ["## Introducere / Introduction", "", self.intro.strip(), ""]
        for i, section in enumerate(self.sections, 1):
            out += [f"## {i}. {section.title}", "", section.body.strip(), ""]
        if self.conclusion:
            out += ["## Recapitulare / Conclusion", "", self.conclusion.strip(), ""]
        return "\n".join(out)

    # -- measurements -------------------------------------------------------
    @property
    def word_count(self) -> int:
        return count_words(self.as_speech())

    @property
    def estimated_minutes(self) -> float:
        """Predicted narration length, using the budget's own speaking rate."""
        wpm = self.budget.wpm if self.budget else config.DEFAULT_VOICE_WPM
        return self.word_count / wpm

    @property
    def budget_deviation(self) -> float:
        """Signed fraction by which the script misses the word budget."""
        if not self.budget or not self.budget.total:
            return 0.0
        return (self.word_count - self.budget.total) / self.budget.total

    @property
    def on_target(self) -> bool:
        return abs(self.budget_deviation) <= config.DURATION_TOLERANCE


# --------------------------------------------------------------------------- #
#  Planning helpers
# --------------------------------------------------------------------------- #
def estimate_pages(n_chars: int) -> float:
    """Roughly 1800 characters per page of an academic PDF."""
    return max(1.0, n_chars / 1800)


def plan_sections(body_words: int, n_chars: int, profile: config.DepthProfile) -> int:
    """
    How many sections to plan.

    The word budget decides the size of a section; the document decides how many
    distinct sections it can meaningfully support. Both are respected: a short
    document with a long target gets fewer, deeper sections rather than padding,
    and a long document with a short target gets a handful of merged sections
    rather than twenty thin ones.
    """
    pages = estimate_pages(n_chars)
    n_by_budget = max(1, round(body_words / profile.preferred_section_words))
    doc_cap = max(1, round(pages * profile.sections_per_10_pages / 10))

    n = min(n_by_budget, profile.max_sections)
    if n > doc_cap:
        # More sections than the document supports - but never let a single
        # section grow past MAX_SECTION_WORDS.
        n = max(doc_cap, math.ceil(body_words / config.MAX_SECTION_WORDS))
    if doc_cap >= 3 and body_words >= 3 * config.MIN_SECTION_WORDS:
        n = max(n, 3)  # a guide with fewer than three beats is hard to follow
    return max(1, min(n, profile.max_sections))


def distribute_quota(total_words: int, weights: list[float]) -> list[int]:
    """
    Split `total_words` across sections in proportion to their weights, keeping
    every section inside [MIN_SECTION_WORDS, MAX_SECTION_WORDS] and making the
    parts add up to the total.
    """
    n = len(weights)
    if n == 0:
        return []
    safe = [max(0.25, min(3.0, float(w or 1.0))) for w in weights]
    scale = sum(safe)
    raw = [total_words * w / scale for w in safe]

    low = min(config.MIN_SECTION_WORDS, total_words // n or 1)
    high = max(config.MAX_SECTION_WORDS, math.ceil(total_words / n))
    clamped = [max(low, min(high, r)) for r in raw]

    # Re-spread the rounding/clamping error over the sections that still have
    # room, so the quotas always add up to `total_words`. Clamping can push a
    # large amount of drift here, so the loop runs until it either lands or can
    # no longer make progress - never on a fixed iteration budget.
    quotas = [int(round(c)) for c in clamped]
    drift = total_words - sum(quotas)
    order = sorted(range(n), key=lambda i: quotas[i], reverse=drift > 0)
    guard = 0
    while drift != 0 and guard < 100_000:
        progressed = False
        for idx in order:
            if drift == 0:
                break
            step = 1 if drift > 0 else -1
            if low <= quotas[idx] + step <= high:
                quotas[idx] += step
                drift -= step
                progressed = True
            guard += 1
        if not progressed:
            break  # every section is at its floor/ceiling
    return quotas


def _already_covered(outline_sections: list[dict], upto: int) -> str:
    """A compact note of what previous sections dealt with (free - no API call)."""
    lines = []
    for s in outline_sections[:upto]:
        focus = s.get("focus", "").strip().replace("\n", " ")
        lines.append(f"- {s.get('title', '').strip()}: {focus}")
    return "\n".join(lines[-8:])  # the last eight are what matters for repetition


def _strip_artifacts(text: str) -> str:
    """
    Last-line defence: remove anything that slipped through the style rules and
    would sound wrong when spoken (markdown marks, stray brackets, list dashes).
    """
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.M)          # markdown headings
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text, flags=re.S)             # bold
    text = re.sub(r"(?<!\w)\*(.+?)\*(?!\w)", r"\1", text, flags=re.S)    # italics
    text = re.sub(r"^\s*[-–—•*]\s+", "", text, flags=re.M)               # bullet markers
    text = re.sub(r"^\s*\d{1,2}[\.\)]\s+", "", text, flags=re.M)         # "1. " list markers
    text = re.sub(r"\[[^\[\]\n]{0,40}\]", "", text)                      # leftover [12]
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# --------------------------------------------------------------------------- #
#  The pipeline
# --------------------------------------------------------------------------- #
def generate_study_guide(
    source_text: str,
    *,
    provider,
    depth: str = config.DEFAULT_DEPTH,
    language: str = "auto",
    style: str = config.DEFAULT_STYLE,
    budget: config.WordBudget | None = None,
    progress: ProgressFn = _noop,
) -> StudyGuide:
    profile = config.DEPTH_PROFILES[depth]
    style_profile = config.LANGUAGE_STYLES[style]
    budget = budget or config.word_budget(config.TARGET_MINUTES_DEFAULT)

    source_text = source_text.strip()
    if len(source_text) < 400:
        raise LLMError("The document is too short to summarise (less than 400 characters of text).")

    system_prompt = prompts.narrator_system(style_profile)
    volumes = chunk_text(source_text, config.MAX_CHARS_PER_REQUEST, min_chars=20_000)
    logger.info(
        "Summarising %s characters in %s volume(s); budget %s words (%.1f min at %.0f wpm).",
        len(source_text), len(volumes), budget.total, budget.target_minutes, budget.wpm,
    )

    # The body budget is shared between volumes in proportion to their length.
    vol_chars = [len(v) for v in volumes]
    vol_budgets = [max(config.MIN_SECTION_WORDS, round(budget.body * c / sum(vol_chars))) for c in vol_chars]
    planned_per_volume = [
        plan_sections(vol_budgets[i], vol_chars[i], profile) for i in range(len(volumes))
    ]

    guide = StudyGuide(
        title="Study guide",
        kind="document",
        language=language,
        overview="",
        budget=budget,
        intro_quota=budget.intro,
        conclusion_quota=budget.conclusion,
    )
    volume_blocks: list[list[SystemBlock]] = []
    carry_over = ""  # recap handed from one volume to the next

    # Honest progress accounting: outline + sections per volume, intro, closing,
    # plus a reserve for the fit pass.
    total_steps = sum(1 + n for n in planned_per_volume) + 2 + FIT_MAX_ROUNDS
    step = 0

    def tick(message: str) -> None:
        nonlocal step
        step += 1
        progress(min(step / total_steps, 0.99), message)

    for vol_index, volume_text in enumerate(volumes, 1):
        vol_note = ""
        if len(volumes) > 1:
            vol_note = (
                f"This is part {vol_index} of {len(volumes)} of a long document. "
                f"Plan only this part.\n"
                + (f"Previously covered, do not repeat: {carry_over}\n" if carry_over else "")
                + "\n"
            )

        system_blocks = [
            SystemBlock(system_prompt),
            SystemBlock(
                "SOURCE DOCUMENT"
                + (f" (part {vol_index} of {len(volumes)})" if len(volumes) > 1 else "")
                + ":\n\n"
                + volume_text,
                cacheable=True,  # written to the prompt cache once, reused by every section
            ),
        ]
        volume_blocks.append(system_blocks)

        # ---- pass 1: the plan ---------------------------------------------
        tick(
            "Reading the document and planning the study guide…"
            + (f" (part {vol_index}/{len(volumes)})" if len(volumes) > 1 else "")
        )
        n_sections = planned_per_volume[vol_index - 1]
        vol_body_words = vol_budgets[vol_index - 1]
        outline = provider.json(
            system_blocks,
            prompts.outline_prompt(
                profile=profile,
                style=style_profile,
                language=language,
                n_sections=n_sections,
                body_words=vol_body_words,
                target_minutes=budget.target_minutes,
                words_per_section=max(1, round(vol_body_words / n_sections)),
                volume_note=vol_note,
            ),
            prompts.OUTLINE_SCHEMA,
            max_tokens=16000,
        )
        outline_sections = [s for s in outline.get("sections", []) if s.get("title")]
        if not outline_sections:
            raise LLMError("The model did not return a usable outline. Try again, or use a shorter excerpt.")

        if vol_index == 1:
            guide.title = outline.get("document_title", "Study guide")
            guide.kind = outline.get("document_kind", "document")
            guide.language = outline.get("detected_language", language)
            guide.overview = outline.get("overview", "")
        else:
            guide.overview = f"{guide.overview} {outline.get('overview', '')}".strip()

        quotas = distribute_quota(
            vol_body_words, [s.get("weight", 1.0) for s in outline_sections]
        )

        # ---- pass 2: the sections -----------------------------------------
        for i, sec in enumerate(outline_sections):
            title = sec.get("title", f"Section {i + 1}").strip()
            quota = quotas[i]
            tick(f"Writing section {len(guide.sections) + 1}: {title} (~{quota} words)")
            previous = _already_covered(outline_sections, i) or carry_over
            body = provider.text(
                system_blocks,
                prompts.section_prompt(
                    profile=profile,
                    style=style_profile,
                    language=language,
                    index=i + 1,
                    total=len(outline_sections),
                    title=title,
                    focus=sec.get("focus", ""),
                    key_points=sec.get("key_points", []),
                    word_quota=quota,
                    previous_recap=previous,
                    next_title=outline_sections[i + 1].get("title") if i + 1 < len(outline_sections) else None,
                ),
                # generous headroom: adaptive thinking shares this budget
                max_tokens=16000,
                effort="high",
            )
            body = _strip_artifacts(body)
            if body:
                guide.sections.append(
                    Section(title=title, body=body, quota=quota, volume=vol_index - 1)
                )

        # ---- continuity between volumes -----------------------------------
        if vol_index < len(volumes) and guide.sections:
            try:
                carry_over = provider.text(
                    [SystemBlock(system_prompt)],
                    prompts.recap_prompt(guide.sections[-1].body[-4000:], language),
                    max_tokens=2000,
                    effort="low",
                )
            except LLMError as exc:  # non-fatal: continuity note only
                logger.warning("Recap between volumes failed: %s", exc)
                carry_over = _already_covered(outline_sections, len(outline_sections))

    # ---- pass 3: opening and closing --------------------------------------
    section_titles = [s.title for s in guide.sections]
    tick(f"Writing the opening (~{budget.intro} words)…")
    try:
        guide.intro = _strip_artifacts(
            provider.text(
                [SystemBlock(system_prompt)],
                prompts.intro_prompt(
                    style=style_profile,
                    language=language,
                    title=guide.title,
                    overview=guide.overview,
                    section_titles=section_titles,
                    word_quota=budget.intro,
                    target_minutes=budget.target_minutes,
                ),
                max_tokens=6000,
                effort="medium",
            )
        )
    except LLMError as exc:
        logger.warning("Intro generation failed: %s", exc)

    tick(f"Writing the closing recap (~{budget.conclusion} words)…")
    recap = "\n".join(f"- {s.title}" for s in guide.sections)
    try:
        guide.conclusion = _strip_artifacts(
            provider.text(
                [SystemBlock(system_prompt)],
                prompts.conclusion_prompt(
                    profile=profile,
                    style=style_profile,
                    language=language,
                    title=guide.title,
                    recap=recap,
                    word_quota=budget.conclusion,
                ),
                max_tokens=8000,
                effort="medium",
            )
        )
    except LLMError as exc:
        logger.warning("Conclusion generation failed: %s", exc)

    # ---- pass 4: measure and fit to the budget ----------------------------
    fit_to_budget(
        guide,
        provider=provider,
        volume_blocks=volume_blocks,
        style=style_profile,
        language=language,
        progress=tick,
    )

    progress(
        1.0,
        f"Done - {guide.word_count:,} words, about {guide.estimated_minutes:.1f} minutes "
        f"(target {budget.target_minutes:g}, off by {guide.budget_deviation:+.0%}).",
    )
    return guide


# --------------------------------------------------------------------------- #
#  The fit pass
# --------------------------------------------------------------------------- #
@dataclass
class _Piece:
    """One resizable chunk of the guide (the opening, a section, the closing)."""

    name: str
    text: str
    quota: int
    blocks: list[SystemBlock]
    apply: Callable[[str], None]

    @property
    def words(self) -> int:
        return count_words(self.text)

    @property
    def excess(self) -> int:
        return self.words - self.quota


def _pieces(guide: StudyGuide, volume_blocks: list[list[SystemBlock]]) -> list[_Piece]:
    first = volume_blocks[0] if volume_blocks else []
    out: list[_Piece] = []

    if guide.intro:
        def set_intro(text: str, g: StudyGuide = guide) -> None:
            g.intro = text

        out.append(_Piece("the opening", guide.intro, guide.intro_quota, first, set_intro))

    for section in guide.sections:
        def set_body(text: str, s: Section = section) -> None:
            s.body = text

        blocks = volume_blocks[section.volume] if section.volume < len(volume_blocks) else first
        out.append(_Piece(f"“{section.title}”", section.body, section.quota, blocks, set_body))

    if guide.conclusion:
        def set_conclusion(text: str, g: StudyGuide = guide) -> None:
            g.conclusion = text

        out.append(
            _Piece("the closing recap", guide.conclusion, guide.conclusion_quota, first, set_conclusion)
        )
    return out


def fit_to_budget(
    guide: StudyGuide,
    *,
    provider,
    volume_blocks: list[list[SystemBlock]],
    style,
    language: str,
    progress: Callable[[str], None] = lambda msg: None,
    max_rounds: int = FIT_MAX_ROUNDS,
) -> None:
    """
    Measure the finished script and resize whatever drifted from its quota.

    Word quotas in the prompt get the model close; this closes the gap. Only the
    worst offenders are rewritten, so the cost is a few extra calls at most, and
    the loop stops as soon as the script is inside `config.SCRIPT_TOLERANCE`.
    """
    budget = guide.budget
    if not budget:
        return
    low, high = budget.tolerance_band

    for round_no in range(1, max_rounds + 1):
        total = guide.word_count
        if low <= total <= high:
            logger.info("Script is on budget: %s words (target %s).", total, budget.total)
            return

        too_long = total > high
        candidates = [
            p
            for p in _pieces(guide, volume_blocks)
            if p.quota > 0
            and p.words > 60
            and (p.excess > 0) == too_long
            and abs(p.excess) > p.quota * FIT_PIECE_TOLERANCE
        ]
        if not candidates:
            logger.info("Script off budget by %+d words but no piece is out of quota.", total - budget.total)
            return

        candidates.sort(key=lambda p: abs(p.excess), reverse=True)
        candidates = candidates[:FIT_MAX_PIECES_PER_ROUND]

        direction = "Trimming" if too_long else "Expanding"
        progress(
            f"{direction} {len(candidates)} passage(s) to hit "
            f"{budget.target_minutes:g} minutes (round {round_no})…"
        )

        for piece in candidates:
            try:
                rewritten = _strip_artifacts(
                    provider.text(
                        piece.blocks,
                        prompts.resize_prompt(
                            style=style,
                            language=language,
                            title=guide.title,
                            current_words=piece.words,
                            target_words=piece.quota,
                            text=piece.text,
                        ),
                        max_tokens=16000,
                        effort="medium",
                    )
                )
            except LLMError as exc:  # non-fatal: keep the original passage
                logger.warning("Resize of %s failed: %s", piece.name, exc)
                continue
            # Only accept a rewrite that actually moved towards the quota.
            if rewritten and abs(count_words(rewritten) - piece.quota) < abs(piece.excess):
                piece.apply(rewritten)
            else:
                logger.info("Rewrite of %s did not improve the fit; keeping the original.", piece.name)

    logger.info(
        "Fit pass finished at %s words (target %s, %+.0f%%).",
        guide.word_count, budget.total, guide.budget_deviation * 100,
    )
