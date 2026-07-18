"""Gradio Blocks interface for SAR Coach: a voice-to-voice behavioral interview agent."""

from __future__ import annotations

import html
import os
from typing import Optional

import gradio as gr
from dotenv import load_dotenv

import agent
import voice

load_dotenv()
voice.cleanup_temp_audio_dir()

PREDEFINED_QUESTIONS = [
    "Tell me about a time you handled ambiguity.",
    "Tell me about a time you solved a difficult problem.",
    "Tell me about a time you influenced a decision.",
    "Tell me about a time you worked through a conflict.",
    "Tell me about a time you demonstrated leadership.",
    "Tell me about a time you made a mistake or failed.",
    "Tell me about a time you managed competing priorities.",
    "Tell me about a time you used data to make a recommendation.",
]

INTRO_TEXT = (
    "Let's practice your behavioral answer. Aim for about 60 to 90 seconds, "
    "and answer when you're ready."
)

# Interviewer voice personas are defined in voice.py (OpenAI base voice + accent
# instruction). Here we just build the dropdown choices and description helper.
DEFAULT_VOICE = voice.DEFAULT_PERSONA
VOICE_CHOICES = [(f"{p['name']} · {p['tag']}", p["id"]) for p in voice.VOICE_PERSONAS]


def describe_voice(persona_id: Optional[str]) -> str:
    """One-line HTML description of the selected interviewer persona."""
    p = voice.get_persona(persona_id)
    return f'<div class="voice-desc"><strong>{p["name"]}</strong> — {p["desc"]}</div>'

_missing_keys = [
    name
    for name in ("OPENAI_API_KEY",)
    if not os.getenv(name)
]


# ---------------------------------------------------------------------------
# Pure-Python formatting helpers (no API calls)
# ---------------------------------------------------------------------------


def build_intro_and_question_text(question: str) -> str:
    return f"{INTRO_TEXT} Here is your question: {question}"


def _esc(text: str) -> str:
    """Escape user/model text before embedding it in HTML."""
    return html.escape(str(text or ""))


SCORE_LABELS = {
    1: "Missing",
    2: "Vague",
    3: "Developing",
    4: "Strong",
    5: "Excellent",
}


def _score_card(name: str, state: dict, is_weakest: bool) -> str:
    key = name.lower()
    score = state.get(f"{key}_score") or 1
    feedback = _esc(state.get(f"{key}_feedback", ""))
    extracted = _esc(state.get(f"{key}_content", "") or state.get(key, ""))
    strengths = state.get(f"{key}_strengths") or []
    missing = state.get(f"{key}_missing") or []

    dots = "".join(
        f'<span class="dot {"on" if i <= score else "off"}"></span>' for i in range(1, 6)
    )
    weak_badge = '<span class="weak-flag">Focus area</span>' if is_weakest else ""

    strengths_html = ""
    if strengths:
        items = "".join(f"<li>{_esc(s)}</li>" for s in strengths)
        strengths_html = f'<div class="chip-block strengths"><span class="chip-label">Strengths</span><ul>{items}</ul></div>'

    missing_html = ""
    if missing:
        items = "".join(f"<li>{_esc(m)}</li>" for m in missing)
        missing_html = f'<div class="chip-block gaps"><span class="chip-label">To improve</span><ul>{items}</ul></div>'

    quoted_html = ""
    if extracted:
        quoted_html = f'<div class="quoted">“{extracted}”</div>'

    return f"""
    <div class="sar-card score-{score} {'is-weak' if is_weakest else ''}">
      <div class="sar-head">
        <div class="sar-title">{name} {weak_badge}</div>
        <div class="sar-score">{score}<span class="denom">/5</span> · {SCORE_LABELS.get(score, '')}</div>
      </div>
      <div class="dots">{dots}</div>
      {quoted_html}
      <p class="sar-feedback">{feedback}</p>
      {strengths_html}
      {missing_html}
    </div>
    """


def _score_strip(state: dict, weakest: str) -> str:
    tiles = ""
    for name in ("Situation", "Action", "Result"):
        key = name.lower()
        score = state.get(f"{key}_score") or 1
        is_weak = key == weakest
        weak_tag = '<div class="st-weak">Weakest</div>' if is_weak else ""
        tiles += (
            f'<div class="score-tile {"weak" if is_weak else ""}">'
            f'<div class="st-name">{name}</div>'
            f'<div class="st-score">{score}<span class="st-denom">/5</span></div>'
            f"{weak_tag}</div>"
        )
    return f'<div class="score-strip">{tiles}</div>'


def format_sar_results(state: dict) -> str:
    weakest = (state.get("weakest_section") or "").lower()
    strip = _score_strip(state, weakest)
    cards = "".join(
        _score_card(name, state, is_weakest=(name.lower() == weakest))
        for name in ("Situation", "Action", "Result")
    )
    return f'{strip}<div class="sar-grid">{cards}</div>'


def format_weakest(state: dict) -> str:
    weakest = (state.get("weakest_section") or "").title()
    return (
        f'<div class="weakest-banner">'
        f"<div><strong>Weakest section: {_esc(weakest)}</strong><br>"
        f"The spoken follow-up below targets this section to help you strengthen it.</div></div>"
    )


def format_duration_block(seconds: float, feedback: Optional[str] = None) -> str:
    dur = voice.format_duration(seconds)
    fb = f'<div class="dur-feedback">{_esc(feedback)}</div>' if feedback else ""
    return (
        f'<div class="duration-pill">'
        f'<span class="dur-value">{dur}</span><span class="dur-label">recorded</span></div>{fb}'
    )


def format_improvements_takeaway(state: dict) -> str:
    improvements = state.get("improvements") or []
    takeaway = _esc(state.get("next_time_takeaway", ""))
    items = "".join(f"<li>{_esc(item)}</li>" for item in improvements)
    return (
        f'<div class="improve-block"><div class="improve-title">What improved</div>'
        f"<ul>{items}</ul></div>"
        f'<div class="takeaway"><div>'
        f"<strong>Takeaway for next time</strong><br>{takeaway}</div></div>"
    )


# ---------------------------------------------------------------------------
# Event handlers
# ---------------------------------------------------------------------------


def start_interview(
    dropdown_value: Optional[str],
    custom_value: Optional[str],
    voice_choice: Optional[str],
    session: dict,
):
    session = dict(session or {})
    question = (custom_value or "").strip() or (dropdown_value or "").strip()
    voice_id = voice_choice or DEFAULT_VOICE

    if not question:
        yield (
            gr.update(visible=False),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(value="Please select a question or enter your own before starting.", visible=True),
            session,
            gr.update(interactive=True),
        )
        return

    yield (
        gr.update(value="Preparing your interview question...", visible=True),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(visible=False),
        session,
        gr.update(interactive=False),
    )

    try:
        spoken_text = build_intro_and_question_text(question)
        audio_path = voice.text_to_speech(spoken_text, persona_id=voice_id)
    except voice.AudioProcessingError as exc:
        yield (
            gr.update(visible=False),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(value=str(exc), visible=True),
            session,
            gr.update(interactive=True),
        )
        return

    session = {"interview_question": question, "interview_voice": voice_id}

    yield (
        gr.update(visible=False),
        gr.update(value=f"### Interview Question\n{question}", visible=True),
        gr.update(value=audio_path, visible=True),
        gr.update(interactive=True, visible=True),
        gr.update(interactive=True, visible=True),
        gr.update(visible=False),
        session,
        gr.update(interactive=False),
    )


def submit_answer(initial_audio_path: Optional[str], session: dict):
    session = dict(session or {})
    question = session.get("interview_question")

    def error_result(message: str):
        return (
            gr.update(visible=False),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(value=message, visible=True),
            session,
            gr.update(interactive=True),
        )

    if not question:
        yield error_result("Please start the interview before submitting an answer.")
        return
    if not initial_audio_path:
        yield error_result("Please record your answer before submitting.")
        return

    yield (
        gr.update(value="Checking your recording...", visible=True),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(visible=False),
        session,
        gr.update(interactive=False),
    )

    try:
        duration = voice.get_audio_duration_seconds(initial_audio_path)
        voice.validate_initial_duration(duration)
    except voice.AudioProcessingError as exc:
        yield error_result(str(exc))
        return

    yield (
        gr.update(value="Transcribing and analyzing your answer...", visible=True),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(visible=False),
        session,
        gr.update(interactive=False),
    )

    try:
        result_state = agent.run_initial_workflow(
            question, initial_audio_path, duration, session.get("interview_voice")
        )
    except Exception:  # noqa: BLE001
        yield error_result("Something went wrong analyzing your answer. Please try again.")
        return

    if result_state.get("error"):
        yield error_result(result_state["error"])
        return

    session.update(result_state)

    yield (
        gr.update(visible=False),
        gr.update(value=result_state.get("original_transcript", ""), visible=True),
        gr.update(
            value=format_duration_block(duration, result_state.get("duration_feedback")),
            visible=True,
        ),
        gr.update(value=format_sar_results(result_state), visible=True),
        gr.update(value=format_weakest(result_state), visible=True),
        gr.update(value=f"**Follow-up question:** {result_state.get('follow_up_question', '')}", visible=True),
        gr.update(value=result_state.get("follow_up_audio_path"), visible=True),
        gr.update(interactive=True, visible=True),
        gr.update(interactive=True, visible=True),
        gr.update(visible=False),
        session,
        gr.update(interactive=False),
    )


def submit_follow_up(follow_up_audio_path: Optional[str], session: dict):
    session = dict(session or {})

    def error_result(message: str):
        return (
            gr.update(visible=False),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(value=message, visible=True),
            session,
            gr.update(interactive=True),
        )

    if not session.get("interview_question") or not session.get("follow_up_question"):
        yield error_result("Please complete the initial answer step first.")
        return
    if not follow_up_audio_path:
        yield error_result("Please record your follow-up response before submitting.")
        return

    yield (
        gr.update(value="Checking your follow-up recording...", visible=True),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(visible=False),
        session,
        gr.update(interactive=False),
    )

    try:
        duration = voice.get_audio_duration_seconds(follow_up_audio_path)
        voice.validate_follow_up_duration(duration)
    except voice.AudioProcessingError as exc:
        yield error_result(str(exc))
        return

    yield (
        gr.update(value="Creating your improved answer and coaching feedback...", visible=True),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(visible=False),
        session,
        gr.update(interactive=False),
    )

    try:
        result_state = agent.run_continuation_workflow(session, follow_up_audio_path, duration)
    except Exception:  # noqa: BLE001
        yield error_result("Something went wrong generating your coaching feedback. Please try again.")
        return

    if result_state.get("error"):
        yield error_result(result_state["error"])
        return

    session.update(result_state)

    yield (
        gr.update(visible=False),
        gr.update(value=result_state.get("follow_up_transcript", ""), visible=True),
        gr.update(value=format_duration_block(duration), visible=True),
        gr.update(value=result_state.get("coaching_audio_path"), visible=True),
        gr.update(value=result_state.get("revised_answer", ""), visible=True),
        gr.update(value=format_improvements_takeaway(result_state), visible=True),
        gr.update(visible=False),
        session,
        gr.update(interactive=False),
    )


def new_interview():
    return (
        gr.update(value=None),  # question_dropdown
        gr.update(value=""),  # custom_question_box
        gr.update(visible=False),  # start_status_md
        gr.update(value="", visible=False),  # question_display_md
        gr.update(value=None, visible=False),  # agent_audio
        gr.update(value=None, visible=False, interactive=False),  # initial_mic
        gr.update(visible=False, interactive=False),  # submit_answer_btn
        gr.update(visible=False),  # answer_status_md
        gr.update(value="", visible=False),  # initial_transcript_box
        gr.update(value="", visible=False),  # initial_duration_md
        gr.update(value="", visible=False),  # sar_results_md
        gr.update(value="", visible=False),  # weakest_md
        gr.update(value="", visible=False),  # follow_up_question_md
        gr.update(value=None, visible=False),  # follow_up_audio
        gr.update(value=None, visible=False, interactive=False),  # follow_up_mic
        gr.update(visible=False, interactive=False),  # submit_followup_btn
        gr.update(visible=False),  # followup_status_md
        gr.update(value="", visible=False),  # follow_up_transcript_box
        gr.update(value="", visible=False),  # follow_up_duration_md
        gr.update(value=None, visible=False),  # coaching_audio
        gr.update(value="", visible=False),  # revised_answer_box
        gr.update(value="", visible=False),  # improvements_takeaway_md
        gr.update(visible=False),  # error_md
        {},  # session_state
        gr.update(interactive=True),  # start_btn
    )


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

THEME = gr.themes.Soft(
    primary_hue="sky",
    secondary_hue="cyan",
    neutral_hue="slate",
)

# Palette: bee9e8 / 62b6cb / 1b4965 / cae9ff / 5fa8d3
#   ink (dark navy) #1b4965 · primary #5fa8d3 · teal #62b6cb · pale #cae9ff · mint #bee9e8
CUSTOM_CSS = """
.gradio-container { max-width: 920px !important; margin: 0 auto !important; color: #1b4965; }

/* Hero header */
.hero {
  background: linear-gradient(135deg, #1b4965 0%, #5fa8d3 100%);
  color: #ffffff; border-radius: 18px; padding: 26px 28px; margin-bottom: 8px;
  box-shadow: 0 10px 30px rgba(27,73,101,0.30);
}
.hero h1 { margin: 0 0 6px 0; font-size: 1.9rem; font-weight: 800; letter-spacing: -0.02em; color: #ffffff; }
.hero p { margin: 0; opacity: 0.97; font-size: 0.98rem; line-height: 1.5; color: #ffffff; }
.hero strong { color: #cae9ff; }
.hero .pills { margin-top: 14px; display: flex; gap: 8px; flex-wrap: wrap; }
.hero .pill {
  background: rgba(255,255,255,0.18); border: 1px solid rgba(202,233,255,0.5);
  padding: 4px 12px; border-radius: 999px; font-size: 0.8rem; font-weight: 600; color: #ffffff;
}

/* Step headings */
.step-h { font-size: 1.05rem; font-weight: 700; color: #1b4965; margin: 2px 0 2px 0; }
.step-h .num {
  display: inline-flex; align-items: center; justify-content: center;
  width: 24px; height: 24px; border-radius: 999px; background: #5fa8d3; color: #ffffff;
  font-size: 0.8rem; font-weight: 700; margin-right: 8px;
}

/* Time-limit callout */
.limit-bar {
  display: flex; gap: 10px; flex-wrap: wrap; align-items: center;
  background: #cae9ff; border: 1px solid #5fa8d3; border-radius: 12px;
  padding: 10px 14px; margin: 4px 0 8px 0;
}
.limit-bar .lb-item { font-size: 0.86rem; color: #1b4965; font-weight: 700; }
.limit-bar .lb-max { color: #12384f; }
.limit-bar .lb-sep { color: #5fa8d3; }
.limit-bar .lb-rec { color: #14607f; }

/* Missing-key warning */
.warn-box {
  background: #fef2f2; border: 1px solid #fecaca; color: #991b1b;
  border-radius: 12px; padding: 12px 14px; font-size: 0.9rem;
}

/* Score summary strip */
.score-strip { display: flex; gap: 12px; margin-bottom: 14px; }
.score-tile {
  flex: 1; background: #ffffff; border: 1px solid #cae9ff; border-radius: 14px;
  padding: 12px 10px; text-align: center; box-shadow: 0 1px 3px rgba(27,73,101,0.06);
}
.score-tile.weak { background: #cae9ff; border-color: #5fa8d3; box-shadow: 0 0 0 2px #62b6cb inset; }
.score-tile .st-name {
  font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: #5fa8d3;
}
.score-tile .st-score { font-size: 1.7rem; font-weight: 800; color: #1b4965; line-height: 1.1; }
.score-tile .st-score .st-denom { font-size: 0.9rem; color: #62b6cb; font-weight: 700; }
.score-tile .st-weak {
  display: inline-block; margin-top: 4px; font-size: 0.64rem; font-weight: 700;
  color: #ffffff; background: #1b4965; border-radius: 999px; padding: 1px 8px;
  text-transform: uppercase; letter-spacing: 0.04em;
}

/* SAR score cards */
.sar-grid { display: grid; grid-template-columns: 1fr; gap: 14px; }
.sar-card {
  background: #ffffff; border: 1px solid #cae9ff; border-left: 5px solid #62b6cb;
  border-radius: 14px; padding: 16px 18px; box-shadow: 0 1px 3px rgba(27,73,101,0.06);
}
.sar-card.is-weak { background: #f2f9ff; border-left-color: #1b4965; box-shadow: 0 0 0 2px #5fa8d3 inset; }
.sar-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; }
.sar-title { font-size: 1.1rem; font-weight: 700; color: #1b4965; }
.sar-score { font-size: 0.95rem; font-weight: 700; color: #1b4965; white-space: nowrap; }
.sar-score .denom { color: #62b6cb; font-weight: 600; }
.weak-flag {
  background: #1b4965; color: #ffffff; font-size: 0.68rem; font-weight: 700;
  padding: 2px 8px; border-radius: 999px; margin-left: 8px; vertical-align: middle;
  text-transform: uppercase; letter-spacing: 0.03em;
}
.dots { margin: 8px 0 10px 0; display: flex; gap: 6px; }
.dot { width: 22px; height: 7px; border-radius: 999px; background: #e6f2fb; }
.dot.on { background: #5fa8d3; }
.is-weak .dot.on { background: #1b4965; }
.quoted {
  font-style: italic; color: #1b4965; background: #eaf6ff; border-radius: 8px;
  padding: 8px 12px; margin-bottom: 10px; font-size: 0.9rem; border-left: 3px solid #62b6cb;
}
.sar-feedback { margin: 0 0 10px 0; color: #1b4965; line-height: 1.55; font-size: 0.95rem; }
.chip-block { margin-top: 8px; }
.chip-label { font-size: 0.78rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.03em; }
.chip-block.strengths .chip-label { color: #14607f; }
.chip-block.gaps .chip-label { color: #1b4965; }
.chip-block ul { margin: 4px 0 0 0; padding-left: 20px; }
.chip-block li { font-size: 0.9rem; color: #274b60; margin: 2px 0; }

/* Weakest banner */
.weakest-banner {
  display: flex; gap: 12px; align-items: flex-start;
  background: linear-gradient(135deg, #cae9ff, #bee9e8); border: 1px solid #5fa8d3;
  border-radius: 14px; padding: 14px 16px; color: #1b4965; line-height: 1.5;
}
.weakest-banner .wb-icon { font-size: 1.3rem; }

/* Duration pill */
.duration-pill {
  display: inline-flex; align-items: center; gap: 8px; background: #eaf6ff;
  border: 1px solid #cae9ff; border-radius: 999px; padding: 6px 14px;
}
.duration-pill .dur-value { font-weight: 800; color: #1b4965; font-size: 1.05rem; }
.duration-pill .dur-label { color: #62b6cb; font-size: 0.8rem; }
.dur-feedback { margin-top: 8px; color: #274b60; font-size: 0.9rem; }

/* Improvements + takeaway */
.improve-block {
  background: #ffffff; border: 1px solid #cae9ff; border-radius: 14px; padding: 14px 18px; margin-bottom: 12px;
}
.improve-title {
  font-size: 0.82rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.03em;
  color: #5fa8d3; margin-bottom: 6px;
}
.improve-block ul { margin: 0; padding-left: 20px; }
.improve-block li { margin: 4px 0; color: #1b4965; line-height: 1.5; }
.takeaway {
  display: flex; gap: 12px; align-items: flex-start; background: #cae9ff;
  border: 1px solid #5fa8d3; border-radius: 14px; padding: 14px 16px; color: #1b4965; line-height: 1.5;
}
.takeaway .tk-icon { font-size: 1.3rem; }

/* Toolbar / theme toggle */
.toolbar-row { justify-content: flex-end !important; margin-bottom: 4px; }
.theme-toggle { max-width: 150px; }
button.theme-toggle {
  background: #1b4965 !important; color: #ffffff !important; border: none !important;
}

/* Voice persona description */
.voice-desc { color: #1b4965; font-size: 0.9rem; margin: 2px 2px 6px 2px; }

/* -------- Night mode overrides (Gradio adds .dark on <body>) -------- */
.dark .gradio-container { color: #e6f2fb; }
.dark .step-h { color: #cae9ff; }
.dark .voice-desc { color: #cae9ff; }
.dark .sar-card, .dark .score-tile, .dark .improve-block {
  background: #14344a; border-color: #2c5f80;
}
.dark .sar-card.is-weak, .dark .score-tile.weak { background: #0f3a52; border-color: #5fa8d3; }
.dark .sar-title, .dark .sar-score, .dark .sar-feedback,
.dark .st-score, .dark .chip-block li, .dark .improve-block li { color: #e6f2fb; }
.dark .sar-score .denom, .dark .st-score .st-denom, .dark .score-tile .st-name { color: #62b6cb; }
.dark .dot { background: #244b63; }
.dark .quoted { background: #0f2a3d; color: #cae9ff; border-left-color: #5fa8d3; }
.dark .limit-bar { background: #123246; border-color: #2c5f80; }
.dark .limit-bar .lb-item, .dark .limit-bar .lb-max, .dark .limit-bar .lb-rec { color: #cae9ff; }
.dark .weakest-banner {
  background: linear-gradient(135deg, #123246, #0f3a3a); border-color: #5fa8d3; color: #e6f2fb;
}
.dark .duration-pill { background: #123246; border-color: #2c5f80; }
.dark .duration-pill .dur-value { color: #e6f2fb; }
.dark .dur-feedback { color: #cae9ff; }
.dark .takeaway { background: #123246; border-color: #5fa8d3; color: #e6f2fb; }
.dark .chip-block.strengths .chip-label { color: #7fd0c8; }
.dark .chip-block.gaps .chip-label { color: #9cc4de; }
.dark .improve-title { color: #7cc0e6; }
"""


def _limit_bar(max_label: str, rec_label: Optional[str] = None) -> str:
    rec = (
        f'<span class="lb-sep">•</span><span class="lb-item lb-rec">Recommended {rec_label}</span>'
        if rec_label
        else ""
    )
    return (
        f'<div class="limit-bar"><span class="lb-item">Time limit</span>'
        f'<span class="lb-sep">•</span><span class="lb-item lb-max">Max {max_label}</span>{rec}'
        "</div>"
    )


with gr.Blocks(title="SAR Coach", theme=THEME, css=CUSTOM_CSS) as demo:
    with gr.Row(elem_classes=["toolbar-row"]):
        theme_toggle_btn = gr.Button("Day / Night", size="sm", elem_classes=["theme-toggle"])

    gr.HTML(
        '<div class="hero"><h1>SAR Coach</h1>'
        "<p>A voice-to-voice behavioral interview practice agent. Speak your answer, get a detailed "
        "score on <strong>Situation</strong>, <strong>Action</strong>, and <strong>Result</strong>, "
        "answer one targeted follow-up, and hear an improved version of your answer.</p>"
        '<div class="pills"><span class="pill">Voice in &amp; out</span>'
        '<span class="pill">Detailed SAR scoring</span>'
        '<span class="pill">Adaptive follow-up</span></div></div>'
    )

    if _missing_keys:
        gr.HTML(
            f'<div class="warn-box"><strong>Setup needed:</strong> missing environment '
            f"variable(s): {', '.join(_missing_keys)}. Set them in your <code>.env</code> file "
            "before using the app.</div>"
        )

    session_state = gr.State({})

    with gr.Group():
        gr.HTML('<div class="step-h"><span class="num">1</span>Choose your question &amp; interviewer</div>')
        question_dropdown = gr.Dropdown(
            choices=PREDEFINED_QUESTIONS, label="Behavioral question", value=None
        )
        custom_question_box = gr.Textbox(
            label="Or enter your own behavioral question",
            placeholder="Tell me about a time...",
        )
        voice_dropdown = gr.Dropdown(
            choices=VOICE_CHOICES,
            value=DEFAULT_VOICE,
            label="Interviewer voice",
        )
        voice_desc_html = gr.HTML(describe_voice(DEFAULT_VOICE))
        start_btn = gr.Button("Start Interview", variant="primary")
        start_status_md = gr.Markdown(visible=False)

    question_display_md = gr.Markdown(visible=False)
    agent_audio = gr.Audio(label="Agent", type="filepath", autoplay=True, interactive=False, visible=False)

    with gr.Group():
        gr.HTML('<div class="step-h"><span class="num">2</span>Record your answer</div>')
        gr.HTML(_limit_bar("3:00", "60–90 seconds"))
        initial_mic = gr.Audio(
            sources=["microphone"],
            type="filepath",
            label="Your answer — recording stops automatically at 3:00",
            max_length=180,
            interactive=False,
            visible=False,
        )
        submit_answer_btn = gr.Button("Submit Answer", variant="primary", interactive=False, visible=False)
        answer_status_md = gr.Markdown(visible=False)

    initial_transcript_box = gr.Textbox(label="Your transcript", interactive=False, visible=False, lines=4)
    initial_duration_md = gr.HTML(visible=False)
    sar_results_md = gr.HTML(visible=False)
    weakest_md = gr.HTML(visible=False)

    follow_up_question_md = gr.Markdown(visible=False)
    follow_up_audio = gr.Audio(
        label="Spoken feedback (scores, weakest section, and your follow-up question)",
        type="filepath", autoplay=True, interactive=False, visible=False,
    )

    with gr.Group():
        gr.HTML('<div class="step-h"><span class="num">3</span>Record your follow-up response</div>')
        gr.HTML(_limit_bar("1:30"))
        follow_up_mic = gr.Audio(
            sources=["microphone"],
            type="filepath",
            label="Your follow-up response — recording stops automatically at 1:30",
            max_length=90,
            interactive=False,
            visible=False,
        )
        submit_followup_btn = gr.Button(
            "Submit Follow-Up", variant="primary", interactive=False, visible=False
        )
        followup_status_md = gr.Markdown(visible=False)

    follow_up_transcript_box = gr.Textbox(
        label="Follow-up transcript", interactive=False, visible=False, lines=3
    )
    follow_up_duration_md = gr.HTML(visible=False)
    coaching_audio = gr.Audio(
        label="Coaching feedback", type="filepath", autoplay=True, interactive=False, visible=False
    )
    revised_answer_box = gr.Textbox(
        label="Improved answer", interactive=False, visible=False, lines=6
    )
    improvements_takeaway_md = gr.HTML(visible=False)

    error_md = gr.Markdown(visible=False)

    new_interview_btn = gr.Button("New Interview", variant="secondary")

    # Toggle Gradio's light/dark theme in-page (no reload, preserves state).
    theme_toggle_btn.click(
        fn=None, inputs=None, outputs=None,
        js="() => { document.body.classList.toggle('dark'); }",
    )

    voice_dropdown.change(
        fn=describe_voice, inputs=[voice_dropdown], outputs=[voice_desc_html]
    )

    start_btn.click(
        fn=start_interview,
        inputs=[question_dropdown, custom_question_box, voice_dropdown, session_state],
        outputs=[
            start_status_md,
            question_display_md,
            agent_audio,
            initial_mic,
            submit_answer_btn,
            error_md,
            session_state,
            start_btn,
        ],
    )

    submit_answer_btn.click(
        fn=submit_answer,
        inputs=[initial_mic, session_state],
        outputs=[
            answer_status_md,
            initial_transcript_box,
            initial_duration_md,
            sar_results_md,
            weakest_md,
            follow_up_question_md,
            follow_up_audio,
            follow_up_mic,
            submit_followup_btn,
            error_md,
            session_state,
            submit_answer_btn,
        ],
    )

    submit_followup_btn.click(
        fn=submit_follow_up,
        inputs=[follow_up_mic, session_state],
        outputs=[
            followup_status_md,
            follow_up_transcript_box,
            follow_up_duration_md,
            coaching_audio,
            revised_answer_box,
            improvements_takeaway_md,
            error_md,
            session_state,
            submit_followup_btn,
        ],
    )

    new_interview_btn.click(
        fn=new_interview,
        inputs=[],
        outputs=[
            question_dropdown,
            custom_question_box,
            start_status_md,
            question_display_md,
            agent_audio,
            initial_mic,
            submit_answer_btn,
            answer_status_md,
            initial_transcript_box,
            initial_duration_md,
            sar_results_md,
            weakest_md,
            follow_up_question_md,
            follow_up_audio,
            follow_up_mic,
            submit_followup_btn,
            followup_status_md,
            follow_up_transcript_box,
            follow_up_duration_md,
            coaching_audio,
            revised_answer_box,
            improvements_takeaway_md,
            error_md,
            session_state,
            start_btn,
        ],
    )


if __name__ == "__main__":
    demo.queue().launch()
