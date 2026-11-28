# 🎧 PDF → Study Guide → Audio

> **Pornire rapidă** (macOS / Linux)
>
> ```bash
> python3 -m venv .venv
> source .venv/bin/activate
> pip install -r requirements.txt
> cp .env.example .env    # apoi pune cheia ta API în .env
> streamlit run app.py
> ```

Turn a long PDF (an academic essay, a textbook chapter, 20–50+ pages of course
notes) into a **thorough spoken study guide**, narrated by **one** high-quality
neural voice.

Not a two-minute abstract and not a two-host podcast: the output is a solo
lecture that walks through the document chapter by chapter, in the document's own
order, written specifically to be *listened to*.

* **Parsing** — `pdfplumber` (+ `pypdf` fallback), full Unicode, with Romanian
  diacritics (ă â î ș ț) preserved and cedilla forms (ş ţ) normalised.
* **Cleaning** — running headers/footers, page numbers, footnote blocks,
  citation brackets, page references, URLs and the final bibliography are removed
  before anything reaches the model or the microphone.
* **Length control** — you ask for an audio duration (3–60 min); that becomes a
  word budget, the budget is divided across the planned sections, and a final
  fit pass measures the script and resizes whatever drifted. The MP3 lands
  inside ±10% of the requested length.
* **Plain language** — by default the narration translates jargon, archaic
  phrasing and scholastic concepts into clear explanations with everyday
  analogies, without softening the facts. An academic register is one click away.
* **Summarising** — Claude (or OpenAI) plans the guide first, then writes it
  section by section, so length is not capped by a single response.
* **Narration** — `edge-tts`: Microsoft Neural voices, **free, no API key, no
  quota**. Real speed control, scrub bar, one-click MP3 download.

---

## 1. Setup

```bash
# 1. get into the project folder
cd "path/to/this/folder"

# 2. create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. install the dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. configure your API key
cp .env.example .env               # Windows: copy .env.example .env
#    then open .env and paste your ANTHROPIC_API_KEY (or OPENAI_API_KEY)
```

## 2. Run

```bash
streamlit run app.py
```

The app opens at <http://localhost:8501>. Then:

1. **Source text** — upload a PDF and press *Extract & clean* (or paste raw
   text). Check what the cleaner removed, and edit the text if you want.
2. **Study guide** — set the depth, the language style and the target duration
   in the sidebar, then press *Generate the study guide*. You get a structured
   view, a per-section word-count table and an editable narration script.
3. **Audio** — press *Generate the audio*, listen in the player and download the
   MP3. The app reports the real duration of the file against your target.

Only the summarisation step needs an API key; the text-to-speech step is free.

---

## 3. Configuration (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `anthropic` | `anthropic` or `openai` |
| `ANTHROPIC_API_KEY` | – | your Claude API key |
| `ANTHROPIC_MODEL` | `claude-opus-5` | any current Claude model id |
| `ENABLE_SERVER_SIDE_FALLBACK` | `true` | server-side refusal fallback; ignored automatically if your account/SDK does not support it |
| `OPENAI_API_KEY` | – | only if `LLM_PROVIDER=openai` |
| `OPENAI_MODEL` | `gpt-4.1` | any current OpenAI model id |
| `OUTPUT_DIR` | `output` | where MP3s and scripts are written |

Everything else — depth profiles, the voice catalogue, the playback speeds, the
volume-splitting threshold — lives in `config.py` and is meant to be edited.

---

## 4. Target duration and the word budget

Move the **Target audio duration** slider (3–60 minutes) and the sidebar shows the
word budget it implies, split into opening, body and closing recap. That budget is
carried all the way through the pipeline: the planner is told how many words it is
planning for, every section prompt carries its own quota, and a final fit pass
measures the finished script and rewrites whatever drifted.

**Why the budget is not simply `minutes × 135`.** The 135 words-per-minute rule of
thumb describes a human lecturer. These neural voices are faster — measured by
timing real synthesis:

| Voice | Words per minute at 1.0× |
|---|---|
| `en-US-AvaMultilingualNeural` | 170 |
| `ro-RO-EmilNeural` | 166 |
| `ro-RO-AlinaNeural` | 165 |
| `en-US-AndrewMultilingualNeural` | 162 |

These are averages of two passages of different shapes — the rate moves a few
percent with the text itself, because comma-heavy prose and paragraph breaks add
pauses. That residual is why the app measures the finished MP3 rather than
trusting the estimate.

Budgeting a 15-minute guide at 135 wpm gives 2,025 words, which Alina reads in
about 12.3 minutes — 16% short (measured). So **“Calibrate the budget to this voice” is on by
default** and uses the measured rate (2,475 words for the same 15 minutes). Turn it
off to get the textbook formula exactly; the sidebar says which one is in use.

The narration-speed slider is part of the calculation too: at 1.2× the voice
delivers 1.2× the words per minute, so the budget grows accordingly.

After synthesis the app measures the MP3 itself and compares it with your target.
If it still misses by more than 10% — a very long document squeezed into five
minutes, or a hand-edited script — it suggests the exact narration speed that
would land on target, one click away.

## 5. Language style

| Style | What it does |
|---|---|
| **Accessible & simple** (default) | Plain everyday words, short direct sentences, active voice. Every technical, archaic, theological or scholastic term is explained the moment it appears, with an everyday analogy. Warm one-to-one mentor tone. Facts, names, dates and distinctions are untouched — only the language is simplified. |
| **Academic formal** | Keeps the scholarly register and the author's own terminology, with a brief gloss on unusual terms. Still written for the ear. |

Both styles obey the same delivery rules: one narrator, no lists, no markdown, no
citation brackets, nothing that refers to something visual.

## 6. Depth settings

The duration slider decides *how long* the guide is; the depth decides *what kind*
of guide fills that time.

| Setting | What you get | Section size it aims for |
|---|---|---|
| **Detailed study guide** | Every chapter explained in narrative form: the arguments, the definitions, the examples. | ~550 words |
| **Comprehensive exam prep** | The same, plus competing positions, nuances, easily-confused distinctions, dates and names, and a closing section on what is most likely to be examined. | ~750 words |

The number of sections follows from the budget divided by that size, capped by how
many distinct sections the document can actually support. Ask for 45 minutes on a
three-page text and you get a few long, deeply explained sections rather than
padding; ask for five minutes on a 50-page book and the planner merges chapters and
says in the plan what it is passing over.

---

## 7. Voices

The dropdown lists curated Microsoft Neural voices, Romanian first:

| Voice | Notes |
|---|---|
| `ro-RO-AlinaNeural` | Romanian, female — warm, clear, the default |
| `ro-RO-EmilNeural` | Romanian, male — calm lecturer |
| `en-US-AndrewMultilingualNeural`, `en-US-AvaMultilingualNeural`, … | multilingual: they read Romanian text acceptably too |
| `en-GB-RyanNeural`, `en-US-JennyNeural`, … | English narration |
| French, German, Spanish, Italian | a pair of voices each |

To see every voice Microsoft offers:

```bash
python cli.py --list-voices ro
```

Add any `ShortName` from that list to `VOICES` in `config.py`.

**Speed.** The sidebar slider changes the speed *at synthesis time*, so the voice
genuinely speaks faster instead of the recording being pitched up. The player
additionally has live 0.75×–2× buttons that do not require re-generating.

---

## 8. Command line (batch use)

```bash
python cli.py curs.pdf                                   # defaults: 15 min, plain language
python cli.py curs.pdf --minutes 30                      # 30 minutes of audio
python cli.py curs.pdf --minutes 10 --style academic     # short, scholarly register
python cli.py curs.pdf --depth exam --language ro \
       --voice ro-RO-EmilNeural --speed 1.15             # exam prep, male voice
python cli.py curs.pdf --minutes 20 --nominal-wpm        # textbook 135 wpm budget
python cli.py notite.txt --no-audio                      # script only
python cli.py --list-voices ro                           # browse voices
```

The run prints the word budget up front and, at the end, the real duration of the
MP3 against the target — plus the `--speed` value that would close the gap if it
missed.

Each run writes `<name>_<timestamp>_script.txt`, `..._study_guide.md` and
`..._<voice>.mp3` into the output folder.

---

## 9. How it works

```
                          target minutes × measured wpm = word budget
                                          │
                                          ▼
PDF ──► pdfplumber / pypdf ──► cleaner ──► LLM (4 passes) ──► edge-tts ──► MP3
        page-by-page text     headers,     1 plan (weights)  sentence-aware
        Unicode preserved     footnotes,   2 sections/quota  chunks, one voice,
                              citations,   3 intro + recap   concatenated MP3
                              references   4 measure & fit        │
                                                                  ▼
                                                        measured duration vs target
```

**Why four passes?** A 45-minute lecture does not fit in one response — the
output-token cap, not the context window, is the binding constraint. So the model
first *plans* the guide from the whole document (which also guarantees the guide
follows the document's real chapter order and skips nothing) and assigns each
section a weight; the body budget is divided by those weights into per-section word
quotas; each section is then written in its own request against its quota; the
opening and closing recap follow. Finally the **fit pass** counts the words, and if
the script is outside ±5% of the budget it rewrites the worst-offending passages —
condensing without dropping facts, or expanding by explaining more rather than
padding — until it lands. In testing, a model that overshot every quota by 90%
was brought back onto the budget exactly.

The full source document is sent as a **cacheable system block**, so every
section is written with the entire document in view — the narrator can reach back
to a definition from chapter one while explaining chapter seven — while the
prompt cache keeps you from paying full price for it on every call. Documents
longer than `MAX_CHARS_PER_REQUEST` (320k characters, roughly 180 pages) are
processed as sequential volumes chained by a short recap.

**Why the narration sounds like speech.** The system prompt carries the chosen
language style and forbids every construct that fails out loud — markdown, bullet lists, citation brackets,
"see figure 3", bare formulas — and requires spoken signposting instead
("the first idea to hold on to is…", "this brings us to…"). Whatever slips
through is stripped mechanically before the text reaches the voice.

---

## 10. Project structure

```
.
├── app.py                 # Streamlit UI (3 steps: source → guide → audio)
├── cli.py                 # same pipeline, headless
├── config.py              # env, word budget, depth profiles, styles, voices
├── requirements.txt
├── .env.example
├── core/
│   ├── pdf_extract.py     # pdfplumber + pypdf, page-by-page
│   ├── text_clean.py      # diacritics, headers, footnotes, citations, reflow
│   ├── chunking.py        # sentence splitting, size-aware chunking
│   ├── prompts.py         # narrator style, word quotas, the four prompts
│   ├── llm.py             # Anthropic / OpenAI providers behind one interface
│   ├── summarizer.py      # plan → quotas → sections → intro/recap → fit pass
│   ├── tts.py             # edge-tts synthesis, chunked, duration measurement
│   └── player.py          # HTML5 player: scrub bar, ±15s, speed buttons
└── output/                # generated MP3s and scripts
```

---

## 11. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| “Very little selectable text was found” | The PDF is a scan. OCR it first: `ocrmypdf in.pdf out.pdf -l ron` (needs `brew install ocrmypdf`). |
| Diacritics look wrong (`comunicnrii`) | The PDF embeds a font without Romanian glyphs. Nothing downstream can recover them — re-export the PDF, or OCR it. |
| Text-to-speech fails or stalls | `edge-tts` needs internet access to Microsoft's endpoint; corporate proxies often block it. Each part is retried three times. |
| A heading or a real paragraph got deleted | Turn the individual cleaning switches off in the sidebar and re-extract; you can also edit the cleaned text by hand. |
| “Rate limited” | Lower the depth, or wait. A 50-page document in exam mode makes roughly 20–30 requests. |
| The audio is much shorter than the target | Check that *Calibrate the budget to this voice* is on. With it off the budget uses 135 wpm and these voices read ~170 wpm. |
| The audio is still off target | The app suggests the exact narration speed that fixes it; one click, then re-render. A hand-edited script is not re-fitted, so its length is whatever you made it. |
| The guide is shorter than expected | Check the cleaning report — if the bibliography cut removed too much, disable *Cut the bibliography at the end*. |
| Streamlit port already in use | `streamlit run app.py --server.port 8502` |

---

## 12. Notes and limits

* No OCR is performed; image-only PDFs need to be OCR'd first.
* Summaries are model-generated. Check them against the source before an exam —
  the guide is a study aid, not a substitute for the document.
* MP3 parts are concatenated as raw MPEG frames, so no `ffmpeg` or `pydub` is
  required anywhere in the pipeline.
* `edge-tts` speaks to a Microsoft endpoint intended for the Edge read-aloud
  feature. It is free and key-less, but it is not a contractual API — keep the
  package up to date if synthesis ever starts failing.
