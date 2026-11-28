"""
PDF -> Study Guide -> Audio
===========================

A Streamlit application that turns a long PDF (20-50+ pages of academic text)
into an in-depth spoken study guide of a chosen length, narrated by a single
neural voice.

Run it with:  streamlit run app.py
"""
from __future__ import annotations

import datetime as dt
import logging
import re
import textwrap
from pathlib import Path

import streamlit as st

import config
from core import tts
from core.chunking import estimate_tokens
from core.llm import LLMError, get_provider
from core.pdf_extract import extract_pdf
from core.player import audio_player_html
from core.summarizer import generate_study_guide
from core.text_clean import clean_pages, clean_raw_text

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

st.set_page_config(
    page_title="PDF → Study Guide → Audio",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
#  Session state
# --------------------------------------------------------------------------- #
DEFAULTS = {
    "source_text": "",
    "source_name": "",
    "clean_bullets": [],
    "extract_warnings": [],
    "n_pages": 0,
    "guide": None,
    "guide_text": "",
    "audio": None,
    "audio_path": None,
    "audio_voice": "",
    "audio_speed": 1.0,
    "audio_target_minutes": None,
    "announce_used": False,
    "script_edited": False,
}
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


def _reset_editor(*keys: str) -> None:
    """Drop stale text_area widget state so a new value is actually shown."""
    for key in keys:
        st.session_state.pop(key, None)


def _slugify(name: str) -> str:
    stem = Path(name or "study_guide").stem
    slug = re.sub(r"[^\w\-]+", "_", stem, flags=re.UNICODE).strip("_").lower()
    return slug[:60] or "study_guide"


def _mmss(minutes: float) -> str:
    total = int(round(minutes * 60))
    return f"{total // 60}:{total % 60:02d}"


def _apply_suggested_speed() -> None:
    """Callback for the 'match the target exactly' button."""
    st.session_state.speed = st.session_state.get("_suggested_speed", 1.0)


# --------------------------------------------------------------------------- #
#  Sidebar - all the settings
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("Settings", anchor=False)

    st.subheader("Summarisation engine", anchor=False)
    provider_name = st.selectbox(
        "LLM provider",
        options=["anthropic", "openai"],
        index=0 if config.LLM_PROVIDER != "openai" else 1,
        format_func=lambda p: "Anthropic (Claude)" if p == "anthropic" else "OpenAI",
    )
    default_model = config.ANTHROPIC_MODEL if provider_name == "anthropic" else config.OPENAI_MODEL
    model_name = st.text_input("Model", value=default_model)
    env_key = config.ANTHROPIC_API_KEY if provider_name == "anthropic" else config.OPENAI_API_KEY
    api_key = st.text_input(
        "API key",
        value="",
        type="password",
        placeholder="loaded from .env" if env_key else "required - paste your key",
        help="Leave empty to use the key from the .env file.",
    )
    if not env_key and not api_key:
        st.warning("No API key found. Add one to `.env` or paste it above.", icon=":material/key:")

    st.divider()
    st.subheader("Study guide", anchor=False)
    depth_key = st.radio(
        "Depth",
        options=list(config.DEPTH_PROFILES.keys()),
        format_func=lambda k: config.DEPTH_PROFILES[k].label,
        index=list(config.DEPTH_PROFILES).index(config.DEFAULT_DEPTH),
    )
    st.caption(config.DEPTH_PROFILES[depth_key].description)

    style_key = st.radio(
        "Language style",
        options=list(config.LANGUAGE_STYLES.keys()),
        format_func=lambda k: config.LANGUAGE_STYLES[k].label,
        index=list(config.LANGUAGE_STYLES).index(config.DEFAULT_STYLE),
    )
    st.caption(config.LANGUAGE_STYLES[style_key].description)

    language = st.selectbox(
        "Output language",
        options=list(config.LANGUAGES.keys()),
        format_func=lambda k: config.LANGUAGES[k],
    )

    st.divider()
    st.subheader("Narration", anchor=False)
    lang_hint = language if language != "auto" else "ro"
    voice_list = config.voices_for_language(lang_hint)
    voice_names = [v.short_name for v in voice_list]
    voice_labels = {v.short_name: v.label for v in voice_list}
    default_voice_idx = voice_names.index(config.DEFAULT_VOICE) if config.DEFAULT_VOICE in voice_names else 0
    voice = st.selectbox(
        "Voice (single narrator)",
        options=voice_names,
        index=default_voice_idx,
        format_func=lambda n: voice_labels.get(n, n),
        help="All voices are Microsoft Neural voices, reached through edge-tts. Free, no key required.",
    )
    speed = st.select_slider(
        "Narration speed",
        options=config.SPEED_OPTIONS,
        value=1.0,
        key="speed",
        format_func=lambda s: f"{s:g}×",
        help="Applied when the audio is generated, so the voice really speaks faster. "
             "The player below can also change speed live.",
    )

    target_minutes = st.slider(
        "Target audio duration (minutes)",
        min_value=config.TARGET_MINUTES_MIN,
        max_value=config.TARGET_MINUTES_MAX,
        value=config.TARGET_MINUTES_DEFAULT,
        step=1,
        help="The study guide is written to fill this much speaking time - no more, no less.",
    )
    calibrate = st.toggle(
        "Calibrate the budget to this voice",
        value=True,
        help=(
            "On: the word budget uses the voice's measured speaking rate, so the MP3 "
            "really lands on the target. Off: the textbook 135 words-per-minute rule, "
            "which makes the audio run about 20% short with these voices."
        ),
    )
    budget = config.word_budget(target_minutes, voice=voice, speed=speed, calibrate=calibrate)
    st.caption(
        f"≈ **{budget.total:,} words** "
        f"({budget.intro:,} opening + {budget.body:,} body + {budget.conclusion:,} recap) "
        f"at {budget.wpm:.0f} wpm"
        + ("" if calibrate else " — textbook rate")
    )

    announce_titles = st.checkbox(
        "Announce section titles out loud",
        value=False,
        help="Off by default: the narration already introduces each part in natural speech.",
    )

    st.divider()
    st.subheader("PDF cleaning", anchor=False)
    opt_headers = st.checkbox("Remove running headers, footers & page numbers", value=True)
    opt_footnotes = st.checkbox("Remove footnote blocks", value=True)
    opt_citations = st.checkbox("Remove citations, page refs & URLs", value=True)
    opt_references = st.checkbox("Cut the bibliography at the end", value=True)

    st.divider()
    st.caption("Files are written to `%s`." % config.OUTPUT_DIR)


# --------------------------------------------------------------------------- #
#  Header
# --------------------------------------------------------------------------- #
st.title("🎧 PDF → Study Guide → Audio", anchor=False)
st.markdown(
    "Upload a long PDF, get a **spoken study guide of the length you ask for** — "
    "planned chapter by chapter, explained in plain language, narrated by a "
    "**single voice**."
)

step1, step2, step3 = st.tabs(
    [":material/description: Source text", ":material/menu_book: Study guide", ":material/headphones: Audio"]
)

# --------------------------------------------------------------------------- #
#  Step 1 - ingest
# --------------------------------------------------------------------------- #
with step1:
    up_tab, paste_tab = st.tabs([":material/upload_file: Upload a PDF", ":material/edit_note: Paste text"])

    with up_tab:
        uploaded = st.file_uploader("PDF file", type=["pdf"], accept_multiple_files=False)
        if uploaded is not None and st.button(
            "Extract & clean", type="primary", key="btn_extract", icon=":material/cleaning_services:"
        ):
            with st.spinner("Extracting text…"):
                try:
                    result = extract_pdf(uploaded.getvalue(), uploaded.name)
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Could not read the PDF: {exc}")
                else:
                    text, report = clean_pages(
                        result.pages,
                        remove_headers=opt_headers,
                        remove_footnotes=opt_footnotes,
                        remove_citations=opt_citations,
                        remove_references=opt_references,
                    )
                    st.session_state.update(
                        source_text=text,
                        source_name=uploaded.name,
                        clean_bullets=report.as_bullets(),
                        extract_warnings=result.warnings,
                        n_pages=result.n_pages,
                        guide=None,
                        guide_text="",
                        audio=None,
                        script_edited=False,
                    )
                    _reset_editor("source_editor", "script_editor")
                    st.success(f"Extracted {result.n_pages} pages · {len(text):,} characters of clean text.")

    with paste_tab:
        pasted = st.text_area("Raw text", height=260, placeholder="Paste the text of your course here…")
        if st.button("Clean & use this text", key="btn_paste", icon=":material/cleaning_services:") and pasted.strip():
            text, report = clean_raw_text(
                pasted,
                remove_footnotes=opt_footnotes,
                remove_citations=opt_citations,
                remove_references=opt_references,
            )
            st.session_state.update(
                source_text=text,
                source_name="pasted_text",
                clean_bullets=report.as_bullets(),
                extract_warnings=[],
                n_pages=max(1, len(text) // 1800),
                guide=None,
                guide_text="",
                audio=None,
                script_edited=False,
            )
            _reset_editor("source_editor", "script_editor")
            st.success(f"{len(text):,} characters ready.")

    if st.session_state.source_text:
        st.divider()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Pages", st.session_state.n_pages or "—")
        c2.metric("Characters", f"{len(st.session_state.source_text):,}")
        c3.metric("≈ Tokens", f"{estimate_tokens(st.session_state.source_text):,}")
        c4.metric("Read in full", f"{len(st.session_state.source_text.split()) / budget.wpm:.0f} min")

        for warning in st.session_state.extract_warnings:
            st.warning(warning, icon=":material/warning:")

        with st.expander("What the cleaner removed", icon=":material/cleaning_services:"):
            for bullet in st.session_state.clean_bullets:
                st.write("• " + bullet)

        with st.expander("Preview / edit the cleaned text", icon=":material/visibility:"):
            edited = st.text_area(
                "Cleaned source text",
                value=st.session_state.source_text,
                height=380,
                key="source_editor",
            )
            if edited != st.session_state.source_text and st.button("Save edits", key="btn_save_src"):
                st.session_state.source_text = edited
                st.success("Source text updated.")

# --------------------------------------------------------------------------- #
#  Step 2 - summarise
# --------------------------------------------------------------------------- #
with step2:
    if not st.session_state.source_text:
        st.info("Load a PDF or paste some text in step 1 first.", icon=":material/description:")
    else:
        profile = config.DEPTH_PROFILES[depth_key]
        style = config.LANGUAGE_STYLES[style_key]

        with st.container(border=True):
            b1, b2, b3 = st.columns(3)
            b1.metric("Target duration", f"{target_minutes} min")
            b2.metric("Word budget", f"{budget.total:,}")
            b3.metric("Style", "Plain language" if style_key == "accessible" else "Academic")
            st.caption(
                f"{profile.label} · {config.LANGUAGES[language]} · narrated by "
                f"{voice} at {speed:g}× ({budget.wpm:.0f} words per minute)"
            )

        if st.button(
            "Generate the study guide", type="primary", key="btn_summarize", icon=":material/auto_awesome:"
        ):
            progress_bar = st.progress(0.0, text="Starting…")
            try:
                provider = get_provider(provider_name, api_key=api_key or None, model=model_name)
                guide = generate_study_guide(
                    st.session_state.source_text,
                    provider=provider,
                    depth=depth_key,
                    language=language,
                    style=style_key,
                    budget=budget,
                    progress=lambda f, m: progress_bar.progress(min(max(f, 0.0), 1.0), text=m),
                )
            except LLMError as exc:
                progress_bar.empty()
                st.error(str(exc))
            except Exception as exc:  # noqa: BLE001
                progress_bar.empty()
                st.exception(exc)
            else:
                progress_bar.empty()
                st.session_state.guide = guide
                st.session_state.guide_text = guide.as_speech(announce_titles=announce_titles)
                st.session_state.announce_used = announce_titles
                st.session_state.script_edited = False
                st.session_state.audio = None
                _reset_editor("script_editor")
                st.balloons()

        guide = st.session_state.guide
        if guide is not None:
            st.success(f"**{guide.title}** — {len(guide.sections)} sections")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Words", f"{guide.word_count:,}", delta=f"{guide.word_count - guide.budget.total:+,}")
            m2.metric(
                "Predicted audio",
                _mmss(guide.estimated_minutes),
                delta=f"{guide.budget_deviation:+.0%} vs target",
                delta_color="normal" if guide.on_target else "inverse",
            )
            m3.metric("Sections", len(guide.sections))
            m4.metric("Target", _mmss(guide.budget.target_minutes))

            if guide.on_target:
                st.caption(
                    f":material/check_circle: Inside the ±{config.DURATION_TOLERANCE:.0%} margin."
                )
            else:
                st.warning(
                    "The script came out "
                    f"{abs(guide.budget_deviation):.0%} "
                    f"{'over' if guide.budget_deviation > 0 else 'under'} the target even after "
                    "the fit pass. Generate the audio and check the real duration, or "
                    "regenerate with a different target.",
                    icon=":material/straighten:",
                )

            with st.expander("Structured view (with headings)", icon=":material/menu_book:"):
                st.markdown(guide.as_markdown())

            with st.expander("Section lengths vs their quota", icon=":material/straighten:"):
                st.dataframe(
                    [
                        {
                            "Section": s.title,
                            "Words": s.words,
                            "Quota": s.quota,
                            "Off by": f"{(s.words - s.quota) / s.quota:+.0%}" if s.quota else "—",
                        }
                        for s in guide.sections
                    ],
                    hide_index=True,
                )

            st.markdown("#### Narration script")
            st.caption("This exact text is what the narrator will read. Edit it freely before generating the audio.")

            if not st.session_state.script_edited and st.session_state.announce_used != announce_titles:
                st.session_state.guide_text = guide.as_speech(announce_titles=announce_titles)
                st.session_state.announce_used = announce_titles
                st.session_state.audio = None
                _reset_editor("script_editor")

            script = st.text_area(
                "Narration script",
                value=st.session_state.guide_text,
                height=460,
                key="script_editor",
                label_visibility="collapsed",
            )
            if script != st.session_state.guide_text:
                st.session_state.guide_text = script
                st.session_state.script_edited = True
                st.session_state.audio = None

            slug = _slugify(st.session_state.source_name)
            with st.container(horizontal=True):
                st.download_button(
                    "Download script (.txt)",
                    data=st.session_state.guide_text.encode("utf-8"),
                    file_name=f"{slug}_script.txt",
                    mime="text/plain",
                    icon=":material/download:",
                )
                st.download_button(
                    "Download study guide (.md)",
                    data=guide.as_markdown().encode("utf-8"),
                    file_name=f"{slug}_study_guide.md",
                    mime="text/markdown",
                    icon=":material/download:",
                )

# --------------------------------------------------------------------------- #
#  Step 3 - audio
# --------------------------------------------------------------------------- #
with step3:
    if not st.session_state.guide_text:
        st.info("Generate a study guide in step 2 first.", icon=":material/auto_awesome:")
    else:
        script = st.session_state.guide_text
        script_words = len(script.split())
        predicted = script_words / budget.wpm
        st.markdown(
            f"**Voice:** {voice}  ·  **Speed:** {speed:g}×  ·  "
            f"**Script:** {script_words:,} words ≈ **{_mmss(predicted)}** of audio "
            f"(target {_mmss(target_minutes)})"
        )
        st.caption(
            "One narrator, start to finish — solo lecture style. Synthesis runs in "
            "sequential parts; a 40-minute guide takes roughly a minute to render."
        )

        if st.button("Generate the audio", type="primary", key="btn_tts", icon=":material/graphic_eq:"):
            progress_bar = st.progress(0.0, text="Contacting the speech service…")
            slug = _slugify(st.session_state.source_name)
            stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = config.OUTPUT_DIR / f"{slug}_{voice}_{stamp}.mp3"
            try:
                result = tts.synthesize(
                    script,
                    voice=voice,
                    speed=speed,
                    out_path=out_path,
                    progress=lambda f, m: progress_bar.progress(min(max(f, 0.0), 1.0), text=m),
                )
            except Exception as exc:  # noqa: BLE001
                progress_bar.empty()
                st.error(f"Text-to-speech failed: {exc}")
            else:
                progress_bar.empty()
                st.session_state.update(
                    audio=result.audio,
                    audio_path=str(result.path),
                    audio_voice=voice,
                    audio_speed=speed,
                    audio_target_minutes=target_minutes,
                )
                st.success(f"Audio ready — saved to `{result.path}`.")

        if st.session_state.audio:
            audio: bytes = st.session_state.audio
            actual = tts.mp3_duration_seconds(audio) / 60
            wanted = st.session_state.audio_target_minutes or target_minutes
            drift = (actual - wanted) / wanted if wanted else 0.0

            d1, d2, d3 = st.columns(3)
            d1.metric("Requested", _mmss(wanted))
            d2.metric(
                "Actual audio",
                _mmss(actual),
                delta=f"{drift:+.0%}",
                delta_color="normal" if abs(drift) <= config.DURATION_TOLERANCE else "inverse",
            )
            d3.metric("File size", f"{len(audio) / (1024 * 1024):.1f} MB")

            if abs(drift) <= config.DURATION_TOLERANCE:
                st.caption(
                    f":material/check_circle: Landed inside the ±{config.DURATION_TOLERANCE:.0%} margin."
                )
            else:
                suggested = min(
                    config.SPEED_OPTIONS,
                    key=lambda s: abs(s - st.session_state.audio_speed * actual / max(wanted, 0.1)),
                )
                st.session_state["_suggested_speed"] = suggested
                st.warning(
                    f"The file runs {abs(drift):.0%} "
                    f"{'longer' if drift > 0 else 'shorter'} than requested. "
                    f"Re-rendering at {suggested:g}× would bring it to about "
                    f"{_mmss(actual * st.session_state.audio_speed / suggested)}.",
                    icon=":material/straighten:",
                )
                st.button(
                    f"Set narration speed to {suggested:g}×",
                    on_click=_apply_suggested_speed,
                    key="btn_fix_speed",
                    icon=":material/speed:",
                    help="Then press “Generate the audio” again.",
                )

            label = f"{st.session_state.audio_voice} · recorded at {st.session_state.audio_speed:g}×"
            if len(audio) <= 30 * 1024 * 1024:
                st.iframe(audio_player_html(audio, label=label), height=190)
            else:
                st.caption(label)
                st.audio(audio, format="audio/mp3")
                st.caption("Large file: using the built-in player. Right-click it to change playback speed.")

            st.download_button(
                "Download MP3",
                data=audio,
                file_name=Path(st.session_state.audio_path).name,
                mime="audio/mpeg",
                type="primary",
                icon=":material/download:",
            )

st.divider()
st.caption(
    textwrap.dedent(
        """\
        Summaries are generated by an LLM from your document — check them against the
        source before an exam. Voices are Microsoft Neural voices via `edge-tts`.
        """
    )
)
