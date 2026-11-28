"""
Central configuration: environment loading, depth profiles, language styles,
the voice catalogue and the target-duration word budget.

Everything that a user might reasonably want to tweak without touching the
application logic lives here.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # reads .env from the project root, if present

# --------------------------------------------------------------------------- #
#  Paths
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / os.getenv("OUTPUT_DIR", "output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
#  LLM configuration
# --------------------------------------------------------------------------- #
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic").strip().lower()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-opus-5").strip()
ENABLE_SERVER_SIDE_FALLBACK = os.getenv(
    "ENABLE_SERVER_SIDE_FALLBACK", "true"
).strip().lower() in {"1", "true", "yes", "on"}

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1").strip()

# How much source text we are willing to put into a single request before the
# document gets split into sequential "volumes". Characters, not tokens - this
# is only a routing heuristic (roughly 4 chars per token for Latin scripts).
MAX_CHARS_PER_REQUEST = 320_000

# --------------------------------------------------------------------------- #
#  Target duration -> word budget
# --------------------------------------------------------------------------- #
TARGET_MINUTES_MIN = 3
TARGET_MINUTES_MAX = 60
TARGET_MINUTES_DEFAULT = 15

# The textbook rule of thumb for spoken delivery. Kept as the fallback budgeting
# constant (target_words = minutes * NOMINAL_WPM).
NOMINAL_WPM = 135.0

# Real speaking rates, measured by synthesising known passages with each voice at
# 1.0x and dividing words by the resulting audio duration. Neural voices are
# noticeably faster than the 135 wpm rule of thumb: budgeting at 135 produced
# audio 16% shorter than requested in testing.
#
# The rate also moves by a few percent with the text itself - comma-heavy prose
# and paragraph breaks add pauses - so the values below average two passages of
# different shapes. The residual error is why the app measures the finished MP3
# and offers a narration-speed correction instead of trusting the estimate.
DEFAULT_VOICE_WPM = 165.0

# The generated audio is accepted when it lands inside this margin of target.
DURATION_TOLERANCE = 0.10
# The script is fitted to a tighter margin than the audio target, so that the
# script error and the voice's own rate variance (a few percent, depending on the
# text) still add up to less than DURATION_TOLERANCE.
SCRIPT_TOLERANCE = 0.05
# Guard rails on how long a single narrated section may become.
MAX_SECTION_WORDS = 1_200
MIN_SECTION_WORDS = 130


@dataclass(frozen=True)
class WordBudget:
    """How many spoken words the guide may use, and how they are split up."""

    target_minutes: float
    wpm: float
    total: int
    intro: int
    body: int
    conclusion: int
    calibrated: bool

    @property
    def tolerance_band(self) -> tuple[int, int]:
        return (
            int(self.total * (1 - SCRIPT_TOLERANCE)),
            int(self.total * (1 + SCRIPT_TOLERANCE)),
        )

    def minutes_for(self, words: int) -> float:
        return words / self.wpm if self.wpm else 0.0


def effective_wpm(voice: str | None, speed: float = 1.0, calibrate: bool = True) -> float:
    """Words per minute this voice actually delivers at `speed`."""
    base = voice_wpm(voice) if calibrate else NOMINAL_WPM
    return base * max(speed, 0.1)


def word_budget(
    target_minutes: float,
    *,
    voice: str | None = None,
    speed: float = 1.0,
    calibrate: bool = True,
) -> WordBudget:
    """
    Turn a target duration into a word budget, split into opening, body and
    closing recap.

    With `calibrate=False` this is exactly the classic rule of thumb,
    `words = minutes * 135`. With `calibrate=True` (the default) the selected
    voice's measured rate is used instead, which is what actually makes the
    finished MP3 land on the requested duration.
    """
    wpm = effective_wpm(voice, speed, calibrate)
    total = max(1, round(target_minutes * wpm))
    intro = _clamp(round(total * 0.07), 90, 400)
    conclusion = _clamp(round(total * 0.11), 120, 700)
    body = max(total - intro - conclusion, round(total * 0.45))
    return WordBudget(
        target_minutes=target_minutes,
        wpm=wpm,
        total=total,
        intro=intro,
        body=body,
        conclusion=conclusion,
        calibrated=calibrate,
    )


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


# --------------------------------------------------------------------------- #
#  Summary depth profiles
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DepthProfile:
    key: str
    label: str
    description: str
    # Preferred size of one narrated section; the word budget divided by this
    # is what decides how many sections the guide gets.
    preferred_section_words: int
    # Upper bound, and how many sections a document of this many pages can
    # meaningfully support.
    max_sections: int
    sections_per_10_pages: float
    # Extra instructions injected into the section-writing prompt.
    extra_instructions: str


DEPTH_PROFILES: dict[str, DepthProfile] = {
    "detailed": DepthProfile(
        key="detailed",
        label="Detailed study guide",
        description=(
            "A thorough, chronological walkthrough of the document: every chapter "
            "explained in narrative form, with the key arguments, definitions and "
            "examples that a student needs in order to understand the material."
        ),
        preferred_section_words=550,
        max_sections=18,
        sections_per_10_pages=1.6,
        extra_instructions=(
            "Explain each idea the way a good lecturer would on a first pass: "
            "define the terms when they first appear, give the reasoning behind "
            "each claim, and keep concrete examples from the source."
        ),
    ),
    "exam": DepthProfile(
        key="exam",
        label="Comprehensive exam prep",
        description=(
            "Everything in the detailed guide, plus exam-oriented depth: competing "
            "positions, nuances, typical confusions, dates, names, cause-effect "
            "chains, and an explicit recap of what is most likely to be examined."
        ),
        preferred_section_words=750,
        max_sections=26,
        sections_per_10_pages=2.2,
        extra_instructions=(
            "Go deeper than a first-pass explanation. Where the source contains "
            "competing interpretations, contrasts, classifications, causes and "
            "consequences, or numbered criteria, narrate them fully and say "
            "explicitly what distinguishes them. Point out, in flowing speech, "
            "which ideas are foundational and easy to confuse with one another. "
            "Keep names, dates and technical terms - they are examinable."
        ),
    ),
}

DEFAULT_DEPTH = "detailed"


# --------------------------------------------------------------------------- #
#  Language style
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LanguageStyle:
    key: str
    label: str
    description: str
    system_rules: str  # appended to the narrator system prompt
    reminder: str      # short reminder repeated in every section prompt


LANGUAGE_STYLES: dict[str, LanguageStyle] = {
    "accessible": LanguageStyle(
        key="accessible",
        label="Accessible & simple (recommended for learning)",
        description=(
            "Plain, everyday language. Jargon, archaic phrasing and scholastic "
            "concepts are translated into clear explanations with familiar "
            "analogies - without losing any factual accuracy."
        ),
        system_rules="""\
HOW TO SPEAK: PLAIN, ACCESSIBLE LANGUAGE
You are a friendly mentor explaining this material one-to-one to a curious
listener who is intelligent but new to the subject. Your job is to make hard
ideas feel easy, never to sound learned.

A. Avoid convoluted academic syntax. Use clear sentences, direct phrasing, and
   everyday vocabulary so that any listener can instantly grasp the concepts
   while on a walk or doing chores.
B. Prefer short and medium sentences. One idea per sentence. Break every long,
   subordinate-clause-heavy construction into two or three simple ones.
C. Use the active voice and concrete subjects: "the emperor taxed the farmers",
   not "a fiscal burden was imposed upon the agrarian population".
D. Every technical, archaic, theological, legal or scholastic term must be
   explained the moment it is first used - in the same breath, not later. Give
   the term, then a plain-language definition, then an everyday analogy or a
   small concrete example: "they argued about *substance* - which, in their
   vocabulary, simply means what a thing really is underneath, the way a chair
   stays a chair whether it is painted red or blue."
E. Prefer a familiar word to a scholarly one whenever the familiar word is
   accurate. If only the technical term is accurate, keep it and explain it.
F. Translate quantities and periods into something a listener can picture:
   "about the size of a small city", "roughly two generations later".
G. Speak warmly and directly to the listener: "notice what happens here",
   "if this sounds strange, think of it this way". Ask the occasional rhetorical
   question and answer it immediately.
H. Simplify the LANGUAGE, never the FACTS. Names, dates, distinctions, causes
   and the author's actual position stay exactly as the source has them. Do not
   flatten a disagreement into a platitude, and do not invent a tidy conclusion
   the source does not support.""",
        reminder=(
            "Remember the style: plain everyday words, short direct sentences, "
            "every technical or archaic term explained immediately with a simple "
            "analogy, a warm one-to-one mentor tone - but the facts, names and "
            "distinctions stay exactly as the source has them."
        ),
    ),
    "academic": LanguageStyle(
        key="academic",
        label="Academic formal",
        description=(
            "Keeps the scholarly register and the author's terminology. Still "
            "written for the ear, but closer to a university lecture."
        ),
        system_rules="""\
HOW TO SPEAK: ACADEMIC REGISTER
You are lecturing to students who already know the field's vocabulary.

A. Keep the discipline's terminology and the author's own distinctions intact,
   with a brief gloss the first time an unusual term appears.
B. Precision comes first, but the sentences must still be speakable: avoid
   nested subordinate clauses that a listener cannot hold in memory.
C. Maintain a measured, scholarly tone. Signpost the structure of the argument
   explicitly as a lecturer would.""",
        reminder=(
            "Remember the style: scholarly register, the author's own "
            "terminology, precise but speakable sentences."
        ),
    ),
}

DEFAULT_STYLE = "accessible"

# --------------------------------------------------------------------------- #
#  Output language
# --------------------------------------------------------------------------- #
LANGUAGES: dict[str, str] = {
    "auto": "Same language as the source document",
    "ro": "Romanian (română)",
    "en": "English",
    "fr": "French (français)",
    "de": "German (Deutsch)",
    "es": "Spanish (español)",
    "it": "Italian (italiano)",
}

# --------------------------------------------------------------------------- #
#  Voice catalogue (Microsoft Neural voices reachable through edge-tts, free)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Voice:
    short_name: str
    label: str
    language: str  # ISO-ish code used to group the dropdown
    # Measured words per minute at 1.0x. Values marked "measured" below were
    # timed against real synthesis; the rest use the family default.
    wpm: float = DEFAULT_VOICE_WPM
    tags: list[str] = field(default_factory=list)


VOICES: list[Voice] = [
    # --- Romanian -----------------------------------------------------------
    Voice("ro-RO-AlinaNeural", "Alina — Romanian, female, warm and clear", "ro", 165.0),   # measured
    Voice("ro-RO-EmilNeural", "Emil — Romanian, male, calm lecturer", "ro", 166.0),        # measured
    # --- English (multilingual voices also read Romanian text well) ---------
    Voice("en-US-AndrewMultilingualNeural", "Andrew — English/multilingual, male, natural", "en", 162.0, ["multilingual"]),   # measured
    Voice("en-US-AvaMultilingualNeural", "Ava — English/multilingual, female, expressive", "en", 170.0, ["multilingual"]),    # measured
    Voice("en-US-BrianMultilingualNeural", "Brian — English/multilingual, male, relaxed", "en", 163.0, ["multilingual"]),
    Voice("en-US-EmmaMultilingualNeural", "Emma — English/multilingual, female, friendly", "en", 165.0, ["multilingual"]),
    Voice("en-US-GuyNeural", "Guy — English (US), male, documentary", "en", 165.0),
    Voice("en-US-JennyNeural", "Jenny — English (US), female, neutral", "en", 165.0),
    Voice("en-GB-RyanNeural", "Ryan — English (UK), male, academic", "en", 163.0),
    Voice("en-GB-SoniaNeural", "Sonia — English (UK), female, articulate", "en", 165.0),
    # --- A few other European voices ---------------------------------------
    Voice("fr-FR-HenriNeural", "Henri — French, male", "fr", 170.0),
    Voice("fr-FR-DeniseNeural", "Denise — French, female", "fr", 170.0),
    Voice("de-DE-ConradNeural", "Conrad — German, male", "de", 155.0),
    Voice("de-DE-KatjaNeural", "Katja — German, female", "de", 155.0),
    Voice("es-ES-AlvaroNeural", "Álvaro — Spanish, male", "es", 175.0),
    Voice("es-ES-ElviraNeural", "Elvira — Spanish, female", "es", 175.0),
    Voice("it-IT-DiegoNeural", "Diego — Italian, male", "it", 170.0),
    Voice("it-IT-ElsaNeural", "Elsa — Italian, female", "it", 170.0),
]

DEFAULT_VOICE = "ro-RO-AlinaNeural"

# Playback / synthesis speeds offered in the UI.
SPEED_OPTIONS: list[float] = [0.9, 1.0, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0]

_VOICES_BY_NAME = {v.short_name: v for v in VOICES}


def voice_wpm(short_name: str | None) -> float:
    """Measured speaking rate of a voice at 1.0x, with a sane default."""
    voice = _VOICES_BY_NAME.get(short_name or "")
    return voice.wpm if voice else DEFAULT_VOICE_WPM


def voices_for_language(lang: str | None = None) -> list[Voice]:
    """Return the catalogue, with the voices of `lang` listed first."""
    if not lang or lang == "auto":
        return list(VOICES)
    preferred = [v for v in VOICES if v.language == lang]
    rest = [v for v in VOICES if v.language != lang]
    return preferred + rest
