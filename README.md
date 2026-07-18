# SAR Coach

**A voice-to-voice behavioral interview practice agent.** Speak your answer to a behavioral
question, get a detailed, critical score on **Situation**, **Action**, and **Result**, answer one
adaptive spoken follow-up that targets your weakest section, and hear an improved version of your
answer read back in the accent of your choice.

You talk to it; it talks back. The whole loop is voice-first — not a chatbot with an audio upload box.

<table>
<tr>
<td width="50%"><img src="docs/interface-light.png" alt="SAR Coach interface — day mode"></td>
<td width="50%"><img src="docs/interface-dark.png" alt="SAR Coach interface — night mode"></td>
</tr>
<tr>
<td align="center"><em>Day mode</em></td>
<td align="center"><em>Night mode</em></td>
</tr>
</table>

After you answer, you get a detailed per-section evaluation with score meters, a highlighted
weakest section, quoted evidence from your own answer, strengths, concrete gaps, an improved
answer, and a one-line takeaway:

<table>
<tr>
<td width="50%"><img src="docs/evaluation-light.png" alt="Detailed SAR evaluation — day mode"></td>
<td width="50%"><img src="docs/evaluation-dark.png" alt="Detailed SAR evaluation — night mode"></td>
</tr>
<tr>
<td align="center"><em>Detailed evaluation — day mode</em></td>
<td align="center"><em>Detailed evaluation — night mode</em></td>
</tr>
</table>

---

## Table of contents

- [Features](#features)
- [Technology stack](#technology-stack)
- [How it works (architecture)](#how-it-works-architecture)
- [Why this is an agent](#why-this-is-an-agent)
- [Interviewer voices & accents](#interviewer-voices--accents)
- [The SAR framework & scoring](#the-sar-framework--scoring)
- [Recording limits](#recording-limits)
- [Project structure](#project-structure)
- [Requirements](#requirements)
- [Setup](#setup)
- [Run](#run)
- [Example session](#example-session)
- [Cost](#cost)
- [Limitations](#limitations)
- [Possible future improvements](#possible-future-improvements)

---

## Features

- **Voice in, voice out.** Record a spoken answer; the agent speaks its questions, feedback, and
  coaching back to you. Turn-based (no full-duplex), which keeps it reliable and easy to follow.
- **Detailed, critical SAR scoring.** Each of Situation, Action, and Result gets a 1–5 score with
  a visual meter, a quote of what you actually said, 2–4 sentences of blunt feedback, specific
  strengths, and concrete gaps to fix. Grading is deliberately strict — it grades like a demanding
  senior interviewer, not a cheerleader.
- **Weakest-section detection.** The lowest-scoring section is computed deterministically (ties
  break Action → Result → Situation) and flagged in the score strip and cards.
- **One adaptive, spoken follow-up.** A single targeted follow-up question focused on your weakest
  section, referencing your actual answer, spoken aloud.
- **Improved answer + coaching.** After your follow-up, the agent writes a natural, spoken-style
  improved answer (never inventing facts or metrics — it uses `[add metric]` placeholders), lists
  2–3 concrete improvements, gives a coaching summary, and a one-line takeaway.
- **Selectable interviewer voices with real regional accents** — Southern American, New York,
  Boston, Texan, Californian, British RP, Australian, and more, each a named persona.
- **Day / night mode** toggle, and a clean, professional blue interface.
- **Visible time limits** with server-side enforcement (3:00 initial, 1:30 follow-up) and separate
  duration coaching that never contaminates the SAR scores.

## Technology stack

| Layer | Technology | Role |
|---|---|---|
| **UI** | [Gradio](https://www.gradio.app/) (Blocks) | Web interface — microphone capture, audio playback, buttons, session state, custom CSS theme, and the day/night toggle. All rendered from Python; no separate frontend build. |
| **Agent orchestration** | [LangGraph](https://langchain-ai.github.io/langgraph/) | Two explicit state-machine workflows (initial + continuation) with typed state, nodes, conditional edges, and short-circuit error routing. This is the "agent" layer that sequences transcription → reasoning → decision → speech. |
| **Reasoning** | [OpenAI](https://platform.openai.com/) `gpt-4o-mini` (chat, JSON mode) | The intelligence layer: SAR scoring/feedback + follow-up generation in one call, and the improved answer + coaching in a second call. Structured JSON output is enforced with JSON mode and validated with Pydantic. |
| **Speech-to-text** | [mlx-whisper](https://github.com/ml-explore/mlx-examples) (local) | Transcribes your recording **on-device** on Apple Silicon — no audio leaves your machine for transcription, no per-minute STT bill. |
| **Text-to-speech** | OpenAI `gpt-4o-mini-tts` | Generates the spoken voice. Accents are steered with natural-language instructions (e.g. *"Speak with a strong New York City accent"*), which is what makes specific regional accents possible. |
| **Validation** | [Pydantic](https://docs.pydantic.dev/) v2 | Typed models for the model's JSON output — enforces integer scores 1–5, required fields, and list coercion, so malformed responses fail safely instead of crashing the UI. |
| **Config** | [python-dotenv](https://github.com/theskumar/python-dotenv) | Loads API keys and model names from a local `.env` (never committed). |
| **Audio utilities** | `ffmpeg` (via mlx-whisper), Python `wave` | Duration detection and decoding for recordings. |

**Design choices worth calling out:**

- **Deterministic where possible.** Weakest-section selection, duration feedback, the intro text,
  the spoken score summary, score cards, and all validation are plain Python — the model is only
  called for genuine reasoning. This keeps it fast, cheap, and predictable.
- **Exactly two model reasoning calls per interview** (one for analysis + follow-up, one for the
  revision + coaching), plus one TTS call per unique spoken line and one local STT pass per
  recording. Results are cached in session state so re-renders never re-bill.
- **Fail-safe parsing.** The reasoning output is validated by Pydantic; raw exceptions, stack
  traces, and API errors are never shown to the user — only friendly messages.

## How it works (architecture)

```text
Microphone recording
        ↓
mlx-whisper speech-to-text (local, on-device)
        ↓
Transcript
        ↓
LangGraph interview workflow
        ↓
OpenAI SAR analysis and response generation
        ↓
Agent response text
        ↓
OpenAI text-to-speech (accent-steered)
        ↓
Spoken response
```

Every turn is strictly turn-based:

```text
Agent audio → user records → speech-to-text → agent reasoning → generated response → text-to-speech → agent audio
```

Two real LangGraph state machines drive the two turns:

```text
Initial turn:       transcribe_initial_answer → analyze_sar → select_weakest_section
                    → prepare_follow_up → generate_follow_up_audio → END

Continuation turn:  transcribe_follow_up → revise_answer
                    → prepare_coaching_response → generate_coaching_audio → END
```

Any node can short-circuit to `END` by setting an `error` on the state, so a failure (bad audio,
network issue, malformed response) stops the graph cleanly instead of calling the next paid service.

## Why this is an agent

- **State** — a typed `InterviewState` (`state.py`) threads transcripts, scores, feedback, the
  weakest section, and the chosen voice through the whole session.
- **Nodes & edges** — two LangGraph graphs chain transcription, reasoning, deterministic scoring,
  and speech generation with conditional error edges.
- **Adaptive decisions** — the weakest SAR section is computed from the three scores and drives
  which follow-up gets asked; if the model's proposed follow-up doesn't actually target that
  section, a deterministic fallback question is substituted.
- **Tool use** — local speech-to-text, OpenAI reasoning, and OpenAI speech generation are invoked
  as external tools from inside graph nodes.
- **Multi-turn memory** — the continuation workflow reuses the original transcript, the SAR
  feedback, and the weakest section to ground the revision in what was actually said.

## Interviewer voices & accents

Pick your interviewer from a dropdown before starting. Each persona pairs an OpenAI base voice with
an accent instruction:

| Persona | Accent |
|---|---|
| **Grace** (default) | General American |
| **Savannah** | Southern American (Georgia / Carolinas) |
| **Beau** | Texan / Southern |
| **Gia** | New York American (female) |
| **Tony** | New York American (male) |
| **Frankie** | Boston American |
| **Aria** | Californian American |
| **Oliver** | British (Received Pronunciation) |
| **Emma** | British |
| **Marcus** | Australian |

Adding more accents (Chicago, Deep South, Cockney, Irish, …) is a one-line addition to
`VOICE_PERSONAS` in [`voice.py`](voice.py) — just add a persona with an accent instruction string.

## The SAR framework & scoring

The app focuses on three sections (Task is folded into Situation, not scored separately):

- **Situation** — context, the challenge, what was unclear, why it mattered, and the stakes.
- **Action** — what *you personally* did, 2–3 specific steps, decisions and reasoning, ownership.
  Answers that only say what "we"/"the team" did are penalized.
- **Result** — outcome, impact, evidence, a measurable result when available, and what changed.
  The model never invents metrics or outcomes.

Scores run 1 (missing) to 5 (rare — specific, quantified, compelling). The rubric is intentionally
harsh, with hard caps: no specifics caps at 2; a Result with no measurable outcome caps at 3; an
Action that leans on "we" caps at 3. Duration is reported as a **separate** coaching signal and
never lowers a SAR score.

## Recording limits

- **Initial answer:** 10s minimum, **3:00 maximum** (recorder auto-stops at 3:00 where the browser
  supports it). Recommended length **60–90 seconds**.
- **Follow-up response:** ~3s minimum, **1:30 maximum**.
- All limits are enforced server-side before any audio is transcribed or sent to OpenAI, and the
  actual recording duration is shown next to your transcript.

## Project structure

```text
app.py            Gradio Blocks UI, event handlers, session state, theme/CSS, voice personas UI
agent.py          OpenAI client, LangGraph workflows, deterministic logic, spoken-feedback builder
voice.py          Local mlx-whisper STT, OpenAI TTS + voice personas, audio duration/limit checks
state.py          TypedDict agent state, Pydantic SAR/revision models, score validation
prompts.py        System and user prompt templates (scoring rubric, anti-fact-invention rules)
requirements.txt
.env.example
docs/             Screenshots used in this README
```

## Requirements

- **Apple Silicon Mac** — mlx-whisper runs on the Apple Neural Engine / GPU.
- **Python 3.11+**
- **`ffmpeg`** (used by Whisper to decode audio): `brew install ffmpeg`
- An **OpenAI API key** (used for reasoning and text-to-speech).

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Fill in `.env`:

```text
OPENAI_API_KEY=your_openai_key
OPENAI_MODEL=gpt-4o-mini
OPENAI_TTS_MODEL=gpt-4o-mini-tts
WHISPER_MODEL=mlx-community/whisper-small.en-mlx
```

Only `OPENAI_API_KEY` is required. `OPENAI_MODEL`, `OPENAI_TTS_MODEL`, and `WHISPER_MODEL` are
optional — sensible defaults are used in code if left blank. On first use, the local Whisper model
is downloaded and cached by Hugging Face; the interviewer voice is chosen in-app.

## Run

```bash
python app.py
```

Open the printed local URL (typically `http://127.0.0.1:7860`).

## Example session

1. Pick **"Tell me about a time you solved a difficult problem."**, choose an interviewer voice
   (e.g. *Tony · New York American*), and click **Start Interview**.
2. Listen to the spoken intro + question, record a ~75-second answer, and click **Submit Answer**.
3. Read your transcript and duration, then the detailed Situation / Action / Result scores with
   strengths and gaps. Your weakest section is flagged, and the agent **speaks** its feedback plus
   one targeted follow-up question.
4. Record a short response to the follow-up and click **Submit Follow-Up**.
5. Hear the spoken coaching, and read the improved answer, 2–3 concrete improvements, and a
   one-sentence takeaway.
6. Toggle **Day / Night** any time. Click **New Interview** to reset.

## Cost

Speech-to-text is local and free. Each interview makes **two `gpt-4o-mini` reasoning calls** and a
handful of **`gpt-4o-mini-tts`** calls (intro, spoken feedback, coaching) — both are inexpensive
OpenAI models, and identical audio is cached so it's never generated twice. Speech generation does
require an internet connection.

## Limitations

- Requires an Apple Silicon Mac for local speech-to-text.
- Single-user, in-memory session state (no accounts, no persistence across restarts).
- Recording limits are enforced authoritatively on the backend; the native recorder shows elapsed
  time against the max, so there is no separate on-screen countdown banner.
- English-focused speech recognition.
- One behavioral question is practiced per session.

## Possible future improvements

- Multi-question practice sessions with a running score history.
- Downloadable transcript / coaching summary (PDF).
- A scoring eval harness (labeled transcripts → measured score deltas) to tune the rubric rigorously.
- More accent personas and adjustable interviewer difficulty.
