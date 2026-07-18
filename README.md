# SAR Coach

A voice-to-voice behavioral interview practice agent. You speak an answer to a behavioral
question, the agent scores it on Situation, Action, and Result, asks one targeted spoken
follow-up about the weakest section, and then speaks back an improved version of your answer
with concise coaching.

**Speech recognition runs entirely on your machine** (local Whisper, no cloud key). Speech
generation and reasoning use the OpenAI API — the spoken voice is OpenAI text-to-speech so it
can produce specific accents (Southern American, New York, Boston, British, Australian, etc.).

- Speech-to-text: [mlx-whisper](https://github.com/ml-explore/mlx-examples) (Apple Silicon)
- Text-to-speech: OpenAI `gpt-4o-mini-tts` (accent-steered interviewer personas)

## Voice-to-voice architecture

```text
Microphone recording
        ↓
mlx-whisper speech-to-text (local)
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

Each turn is strictly turn-based (no full-duplex audio):

```text
Agent audio → user records → speech-to-text → agent reasoning → generated response → text-to-speech → agent audio
```

## Why this is agentic

- **State**: a typed `InterviewState` (see `state.py`) is threaded through the whole session —
  transcripts, scores, feedback, and the weakest section all persist across turns.
- **Nodes & edges**: two real LangGraph graphs (`agent.py`) chain transcription, OpenAI
  reasoning, deterministic scoring logic, and OpenAI speech generation, with conditional
  edges that short-circuit to `END` on any error instead of continuing blindly.
- **Adaptive decisions**: the weakest SAR section is computed deterministically from the three
  scores (tie-break: Action > Result > Situation) and drives which follow-up question gets asked.
- **Tool use**: local mlx-whisper STT and OpenAI (TTS + reasoning) are
  invoked as external tools from inside graph nodes, not just glued together in the UI layer.
- **Multi-turn memory**: the continuation workflow reuses the original transcript, SAR feedback,
  and weakest section from the first turn to ground the revision in what was already said.

## Features

- Predefined or custom behavioral interview questions
- Spoken agent questions, feedback, and follow-ups via OpenAI TTS, with selectable interviewer
  personas and specific accents (Southern American, New York, Boston, British, Australian, and more)
- Microphone recording with visible 3:00 / 60-90s (initial) and 1:30 (follow-up) limits
- Local mlx-whisper speech-to-text transcription (exact transcript, no silent cleanup)
- OpenAI-based Situation/Action/Result scoring (1-5), spoken feedback, and a weakest-section flag
- Deterministic weakest-section detection and a single targeted, spoken follow-up question
- OpenAI-based revised answer + coaching feedback after the follow-up
- Duration-based coaching signal, kept separate from SAR scores
- New Interview reset

## Project structure

```text
app.py            Gradio Blocks UI, event handlers, session state
agent.py          OpenAI client, LangGraph workflows, deterministic logic
voice.py          Local mlx-whisper STT, OpenAI TTS + voice personas, audio duration/limits
state.py          TypedDict agent state, Pydantic SAR/revision models
prompts.py        System and user prompt templates
requirements.txt
.env.example
```

## Requirements

- Apple Silicon Mac (mlx-whisper runs on the Apple Neural Engine / GPU)
- Python 3.11+
- `ffmpeg` installed (used by whisper to decode audio): `brew install ffmpeg`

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

Only `OPENAI_API_KEY` is required. `OPENAI_MODEL`, `OPENAI_TTS_MODEL`, and `WHISPER_MODEL`
are optional — sensible defaults are used in code if left blank.

On first use, the local Whisper model is downloaded and cached by Hugging Face. The interviewer
voice is chosen from a dropdown in the app (default: Grace, General American); OpenAI TTS
generates the spoken audio at request time.

## Run

```bash
python app.py
```

Open the printed local URL (typically `http://127.0.0.1:7860`).

## Example user flow

1. Pick "Tell me about a time you solved a difficult problem." and click **Start Interview**.
2. Listen to the spoken intro + question, then record a ~75 second spoken answer and click
   **Submit Answer**.
3. Read your transcript, duration, and Situation/Action/Result scores + feedback. The weakest
   section (e.g. Action) is highlighted with one targeted follow-up question, spoken aloud.
4. Record a short response to the follow-up and click **Submit Follow-Up**.
5. Listen to the spoken coaching response and read the improved answer, 2-3 concrete
   improvements, and a one-sentence takeaway.
6. Click **New Interview** to reset and try another question.

## Recording limits

- Initial answer: 10s minimum, 3:00 maximum (hard reject above 3:00; recordings auto-stop at
  3:00 where the browser supports it). Recommended length: 60-90 seconds.
- Follow-up response: ~3s minimum, 1:30 maximum.
- All limits are enforced server-side before any audio is transcribed or sent to OpenAI.

## Current limitations

- Requires an Apple Silicon Mac for mlx-whisper; first run downloads speech models.
- Single-user, in-memory session state (no accounts, no persistence across restarts).
- No fine-grained on-screen countdown/30-second warning banner — the native recorder shows
  elapsed time against the configured max length, and the backend is the authoritative limit
  enforcer, per the MVP's "no unnecessary custom JavaScript" constraint.
- English-only speech recognition and synthesis.
- Only one behavioral question is practiced per session.

## Possible future improvements

- Multi-question practice sessions with a running score history
- Downloadable transcript/coaching PDF summary
- Additional TTS voice choices in the UI
- Configurable interview difficulty or industry-specific question banks
