#!/usr/bin/env python3
"""
Headless version of the app - useful for batching a whole folder of courses.

Examples
--------
    python cli.py curs.pdf
    python cli.py curs.pdf --minutes 20 --style accessible
    python cli.py curs.pdf --depth exam --language ro --voice ro-RO-EmilNeural --speed 1.15
    python cli.py notite.txt --no-audio
    python cli.py --list-voices ro
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import re
import sys
from pathlib import Path

import config
from core import tts
from core.llm import LLMError, get_provider
from core.pdf_extract import extract_pdf
from core.summarizer import generate_study_guide
from core.text_clean import clean_pages, clean_raw_text


def _progress(fraction: float, message: str) -> None:
    bar = "█" * int(fraction * 24)
    print(f"\r[{bar:<24}] {fraction:5.0%}  {message[:70]:<70}", end="", file=sys.stderr, flush=True)
    if fraction >= 1.0:
        print(file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(description="PDF -> spoken study guide")
    parser.add_argument("input", nargs="?", help="PDF or plain-text file")
    parser.add_argument("--depth", choices=list(config.DEPTH_PROFILES), default=config.DEFAULT_DEPTH)
    parser.add_argument(
        "--minutes", type=float, default=config.TARGET_MINUTES_DEFAULT,
        help=f"target audio duration in minutes (default {config.TARGET_MINUTES_DEFAULT})",
    )
    parser.add_argument(
        "--style", choices=list(config.LANGUAGE_STYLES), default=config.DEFAULT_STYLE,
        help="language style of the narration (default: accessible plain language)",
    )
    parser.add_argument(
        "--nominal-wpm", action="store_true",
        help="budget with the textbook 135 wpm instead of the voice's measured rate "
             "(the audio will then run roughly 20%% short)",
    )
    parser.add_argument("--language", choices=list(config.LANGUAGES), default="auto")
    parser.add_argument("--provider", choices=["anthropic", "openai"], default=config.LLM_PROVIDER)
    parser.add_argument("--model", default=None, help="Override the model id")
    parser.add_argument("--voice", default=config.DEFAULT_VOICE)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--announce-titles", action="store_true", help="Read section titles out loud")
    parser.add_argument("--no-audio", action="store_true", help="Only write the script, skip TTS")
    parser.add_argument("--out-dir", default=str(config.OUTPUT_DIR))
    parser.add_argument("--list-voices", metavar="PREFIX", nargs="?", const="", default=None,
                        help="List the live Microsoft voice catalogue (optionally filtered, e.g. 'ro')")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    if args.list_voices is not None:
        for v in tts.list_available_voices(args.list_voices or None):
            print(f"{v['ShortName']:<38} {v['Gender']:<7} {v.get('FriendlyName', '')}")
        return 0

    if not args.input:
        parser.error("an input file is required (or use --list-voices)")

    src = Path(args.input)
    if not src.exists():
        parser.error(f"file not found: {src}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^\w\-]+", "_", src.stem, flags=re.UNICODE).strip("_").lower()[:60] or "study_guide"
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")

    # ---- 1. text -----------------------------------------------------------
    if src.suffix.lower() == ".pdf":
        extraction = extract_pdf(src.read_bytes(), src.name)
        for warning in extraction.warnings:
            print(f"warning: {warning}", file=sys.stderr)
        text, report = clean_pages(extraction.pages)
        print(f"Extracted {extraction.n_pages} pages.", file=sys.stderr)
    else:
        text, report = clean_raw_text(src.read_text(encoding="utf-8"))
    for bullet in report.as_bullets():
        print(f"  cleaned: {bullet}", file=sys.stderr)

    # ---- 2. summary --------------------------------------------------------
    budget = config.word_budget(
        args.minutes, voice=args.voice, speed=args.speed, calibrate=not args.nominal_wpm
    )
    print(
        f"Target {args.minutes:g} min -> {budget.total:,} words "
        f"at {budget.wpm:.0f} wpm ({args.voice} at {args.speed:g}x).",
        file=sys.stderr,
    )
    try:
        provider = get_provider(args.provider, model=args.model)
        guide = generate_study_guide(
            text,
            provider=provider,
            depth=args.depth,
            language=args.language,
            style=args.style,
            budget=budget,
            progress=_progress,
        )
    except LLMError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    script = guide.as_speech(announce_titles=args.announce_titles)
    script_path = out_dir / f"{slug}_{stamp}_script.txt"
    md_path = out_dir / f"{slug}_{stamp}_study_guide.md"
    script_path.write_text(script, encoding="utf-8")
    md_path.write_text(guide.as_markdown(), encoding="utf-8")
    print(
        f"Script:      {script_path}  ({guide.word_count:,} words, "
        f"≈ {guide.estimated_minutes:.1f} min, {guide.budget_deviation:+.0%} vs target)"
    )
    print(f"Study guide: {md_path}")

    # ---- 3. audio ----------------------------------------------------------
    if args.no_audio:
        return 0
    mp3_path = out_dir / f"{slug}_{stamp}_{args.voice}.mp3"
    try:
        result = tts.synthesize(
            script, voice=args.voice, speed=args.speed, out_path=mp3_path, progress=_progress
        )
    except Exception as exc:  # noqa: BLE001
        print(f"error: text-to-speech failed: {exc}", file=sys.stderr)
        return 1
    drift = (result.duration_minutes - args.minutes) / args.minutes if args.minutes else 0.0
    print(
        f"Audio:       {result.path}  ({result.size_mb:.1f} MB, "
        f"{result.duration_minutes:.1f} min, {drift:+.0%} vs the {args.minutes:g} min target)"
    )
    if abs(drift) > config.DURATION_TOLERANCE:
        suggested = args.speed * result.duration_minutes / args.minutes
        print(
            f"             tip: re-run with --speed {suggested:.2f} to land on target.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
