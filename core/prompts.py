"""
All prompt text lives here.

Two things drive every prompt:

*  **Delivery** - everything the model writes is read aloud by ONE narrator, so
   the prompts forbid every construct that sounds wrong in speech (markdown,
   bullet lists, citation brackets, bare formulas, "see figure 3").
*  **Budget** - the user asks for an audio duration, which is turned into a word
   budget in `config.word_budget()`. Each prompt carries the exact word quota
   for the piece it is generating, so the finished MP3 lands on the requested
   length instead of wherever the model happened to stop.
"""
from __future__ import annotations

from config import DepthProfile, LANGUAGE_STYLES, LanguageStyle, WordBudget

# --------------------------------------------------------------------------- #
#  System prompt - constant for a whole run, so it stays in the prompt cache
# --------------------------------------------------------------------------- #
BASE_SYSTEM = """\
You are an experienced teacher who prepares spoken study guides.

Your output is fed directly into a text-to-speech engine and read aloud by ONE
single narrator. It is a solo lecture, never a dialogue. Therefore:

RULES OF DELIVERY
1. Write continuous, flowing prose in complete sentences. Never use bullet
   points, numbered lists, markdown, headings with hash marks, asterisks,
   tables, or any other visual formatting.
2. Never write citation brackets, reference markers, footnote numbers, page
   numbers, URLs, or parenthetical source references. If a source or author
   genuinely matters, name them inside the sentence: "as Ionescu argues in his
   1998 study".
3. Never address a second speaker, never write speaker labels, never write
   stage directions, and never say things like "in this podcast" or "welcome
   back". You are one voice giving one lecture.
4. Never refer to anything visual: no "as you can see in figure 2", no "the
   table below", no "on page 42". If the source relies on a figure or table,
   describe its content in words.
5. Spell out what does not survive being read aloud: write mathematical and
   chemical expressions in words, expand abbreviations the first time they
   appear, and write symbols such as %, §, &, → as words.
6. Use explicit spoken signposting so a listener can follow without seeing the
   text: "the first idea to hold on to is...", "this brings us to...",
   "before moving on, notice that...", "to sum up this part...".
7. Enumerations are fine, but speak them: "there are three conditions here.
   The first is ... The second ... And the third ...".
8. Never invent content that is not supported by the source document. If the
   source is unclear on a point, say so plainly in one short sentence.
9. Do not write any meta-commentary about your task, and do not announce what
   you are about to do. Produce only the lecture text itself.
10. Respect the word quota you are given for each piece of the guide. It exists
    because the listener asked for an audio file of a specific length.
"""


def narrator_system(style: str | LanguageStyle) -> str:
    """The full system prompt: delivery rules plus the chosen language style."""
    profile = style if isinstance(style, LanguageStyle) else LANGUAGE_STYLES[style]
    return f"{BASE_SYSTEM}\n{profile.system_rules}\n"


def style_of(style: str | LanguageStyle) -> LanguageStyle:
    return style if isinstance(style, LanguageStyle) else LANGUAGE_STYLES[style]


# --------------------------------------------------------------------------- #
#  Language handling
# --------------------------------------------------------------------------- #
_LANG_NAMES = {
    "ro": "Romanian",
    "en": "English",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "it": "Italian",
}


def language_clause(language: str) -> str:
    if language == "auto" or language not in _LANG_NAMES:
        return (
            "Write in the same language as the source document. Match its register "
            "and keep its technical terminology in that language."
        )
    name = _LANG_NAMES[language]
    clause = f"Write in {name}, regardless of the language of the source document."
    if language == "ro":
        clause += (
            " Use correct Romanian diacritics throughout (ă, â, î, ș, ț) - the "
            "speech engine depends on them for correct pronunciation."
        )
    return clause


def quota_clause(words: int, tolerance: float = 0.1) -> str:
    """The word-count instruction shared by every generation prompt."""
    low, high = int(words * (1 - tolerance)), int(words * (1 + tolerance))
    return (
        f"WORD QUOTA: write between {low} and {high} words - aim for {words}. "
        "This is a hard requirement: the text is being turned into an audio file "
        "of a fixed length. Do not pad with filler to reach it, and do not stop "
        "early either - choose how much detail to give so that the content "
        "naturally fills the quota."
    )


# --------------------------------------------------------------------------- #
#  Step 1 - outline
# --------------------------------------------------------------------------- #
OUTLINE_SCHEMA = {
    "type": "object",
    "properties": {
        "document_title": {
            "type": "string",
            "description": "The real title of the document, or a faithful descriptive title.",
        },
        "document_kind": {
            "type": "string",
            "description": "E.g. 'academic essay', 'textbook chapter', 'lecture notes'.",
        },
        "detected_language": {
            "type": "string",
            "description": "ISO 639-1 code of the language the source is written in.",
        },
        "overview": {
            "type": "string",
            "description": "Three to five sentences describing the argument of the whole document.",
        },
        "sections": {
            "type": "array",
            "description": "The chapters/themes, in the order they appear in the document.",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Short title, spoken-friendly."},
                    "focus": {
                        "type": "string",
                        "description": "2-4 sentences: exactly what this part of the document covers.",
                    },
                    "key_points": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "The specific claims, terms, names and dates this section must cover.",
                    },
                    "weight": {
                        "type": "number",
                        "description": (
                            "How large a share of the spoken guide this section deserves, "
                            "from 0.5 (brief) to 2.0 (the heart of the document). Use 1.0 "
                            "for an average section; the weights are used to divide the "
                            "available speaking time."
                        ),
                    },
                },
                "required": ["title", "focus", "key_points", "weight"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["document_title", "document_kind", "detected_language", "overview", "sections"],
    "additionalProperties": False,
}


def outline_prompt(
    *,
    profile: DepthProfile,
    style: str | LanguageStyle,
    language: str,
    n_sections: int,
    body_words: int,
    target_minutes: float,
    words_per_section: int,
    volume_note: str = "",
) -> str:
    fit = _budget_fit_clause(words_per_section)
    return f"""\
Read the source document that was given to you in the system context and produce a
plan for a spoken study guide.

THE BUDGET YOU ARE PLANNING FOR
The listener asked for roughly {target_minutes:g} minutes of audio. That is about
{body_words:,} words of narration for the main body, to be divided into about
{n_sections} sections of roughly {words_per_section:,} words each.
{fit}

{volume_note}Break the document into {n_sections} sections that follow the document's
OWN order - chronologically by chapter, or by theme where the document is organised
thematically. Do not reorder the material and do not merge chapters that are far apart.

For each section, list the key points that the narration must cover: the central
claims, the definitions, the names, the dates, the distinctions, the examples that
carry the argument. Be specific - "the author defines alienation as ..." rather
than "the author defines some concepts".

Give each section a weight between 0.5 and 2.0 saying how much of the speaking time
it deserves. The heart of the document gets more; background and asides get less.

Depth setting: {profile.label}. {profile.description}

{language_clause(language)} The titles and focus descriptions must be in that same
language.

Return only the JSON object described by the schema."""


def _budget_fit_clause(words_per_section: int) -> str:
    """Tell the planner what to do when the budget and the document mismatch."""
    return (
        "Plan to that budget. If the document holds far more material than the "
        "budget allows, do not try to mention everything: decide what matters "
        "most, merge related chapters into one section, and say in the focus "
        "which secondary material is being passed over. If the document is short "
        "relative to the budget, do not pad - plan to explain the same material "
        "more slowly and more concretely, with more worked examples, more "
        "background and more careful definitions."
    )


# --------------------------------------------------------------------------- #
#  Step 2 - section narration
# --------------------------------------------------------------------------- #
def section_prompt(
    *,
    profile: DepthProfile,
    style: str | LanguageStyle,
    language: str,
    index: int,
    total: int,
    title: str,
    focus: str,
    key_points: list[str],
    word_quota: int,
    previous_recap: str,
    next_title: str | None,
) -> str:
    st = style_of(style)
    points = "\n".join(f"- {p}" for p in key_points) or "- (derive them from the source)"
    previous = (
        f"What the listener has already heard, so do not repeat it:\n{previous_recap}\n"
        if previous_recap
        else "This is the first section of the guide.\n"
    )
    bridge = (
        f"End with one sentence that leads naturally into the next section, which is about: {next_title}."
        if next_title
        else "End by rounding off this section; the closing summary comes separately, so do not write a conclusion for the whole document."
    )
    return f"""\
Write section {index} of {total} of the spoken study guide.

Section title: {title}
What it covers: {focus}

The narration must cover these points, using the source document as the only
source of truth:
{points}

{previous}
{quota_clause(word_quota)}

{profile.extra_instructions}

{st.reminder}

Open the section by naming its subject in a natural spoken way, without reading a
heading out loud. {bridge}

{language_clause(language)}

Write only the narration text for this section. No title line, no markdown, no
lists, no citations."""


# --------------------------------------------------------------------------- #
#  Step 3 - opening and closing
# --------------------------------------------------------------------------- #
def intro_prompt(
    *,
    style: str | LanguageStyle,
    language: str,
    title: str,
    overview: str,
    section_titles: list[str],
    word_quota: int,
    target_minutes: float,
) -> str:
    st = style_of(style)
    titles = "; ".join(section_titles)
    return f"""\
Write the opening of the spoken study guide for "{title}".

Tell the listener what the document is, what its central argument or purpose is,
why it matters, and how the guide is going to proceed. Announce the route in
flowing speech - mention the main stages without reading a list of headings aloud.
You may mention that the whole guide runs about {target_minutes:g} minutes.

The stages are: {titles}

The document in one paragraph: {overview}

{quota_clause(word_quota, tolerance=0.15)}

{st.reminder}

{language_clause(language)}

Write only the opening narration. No title line, no lists, no markdown."""


def conclusion_prompt(
    *,
    profile: DepthProfile,
    style: str | LanguageStyle,
    language: str,
    title: str,
    recap: str,
    word_quota: int,
) -> str:
    st = style_of(style)
    exam_clause = (
        "Then spend the rest of the closing on exam preparation: state plainly "
        "which ideas are the most likely to be examined, which distinctions are "
        "most often confused, and what a strong answer would need to mention. "
        "Phrase this as spoken advice, not as a list."
        if profile.key == "exam"
        else "Then close with a few sentences on what the listener should take "
        "away and hold on to."
    )
    return f"""\
Write the closing of the spoken study guide for "{title}".

Start by drawing the whole argument together - not a list of the sections, but the
thread that runs through them. {exam_clause}

Here is what has been covered, section by section:
{recap}

{quota_clause(word_quota, tolerance=0.15)}

{st.reminder}

{language_clause(language)}

Write only the closing narration. No lists, no markdown, no citations."""


def recap_prompt(text: str, language: str) -> str:
    return f"""\
In no more than 90 words, note down what the following passage of a study guide
covered, so that the next section does not repeat it. Write plain prose, no lists.
{language_clause(language)}

Passage:
{text}"""


# --------------------------------------------------------------------------- #
#  Step 4 - fitting the script to the budget
# --------------------------------------------------------------------------- #
def resize_prompt(
    *,
    style: str | LanguageStyle,
    language: str,
    title: str,
    current_words: int,
    target_words: int,
    text: str,
) -> str:
    """Rewrite one passage to hit its word quota, without losing content."""
    st = style_of(style)
    shrinking = current_words > target_words
    if shrinking:
        instruction = (
            f"This passage runs {current_words} words and has to come down to about "
            f"{target_words}. Tighten it: cut repetition, merge sentences that make the "
            "same point, and drop decorative phrasing. Every fact, name, date, "
            "definition and distinction in the passage must survive - you are "
            "compressing the wording, not dropping content."
        )
    else:
        instruction = (
            f"This passage runs {current_words} words and has to grow to about "
            f"{target_words}. Expand it by explaining more, not by padding: unfold the "
            "reasoning behind each claim, define the terms more carefully, add a "
            "concrete example or an everyday analogy from the source material, and "
            "spell out consequences the passage currently assumes. Do not repeat "
            "yourself, do not add filler sentences, and do not invent facts that are "
            "not supported by the source document."
        )
    return f"""\
Rewrite one passage of the spoken study guide "{title}".

{instruction}

{quota_clause(target_words, tolerance=0.08)}

{st.reminder}

Keep the same subject, the same order of ideas, the same opening move and the same
closing transition. Continuous spoken prose only: no markdown, no lists, no
citations, no headings.

{language_clause(language)}

Return only the rewritten passage.

THE PASSAGE:
{text}"""
