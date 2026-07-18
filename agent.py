"""OpenAI client, LangGraph workflows, and SAR reasoning logic.

Two small LangGraph workflows drive the two conversational turns:

    initial workflow:      transcribe_initial_answer -> analyze_sar ->
                            select_weakest_section -> prepare_follow_up ->
                            generate_follow_up_audio -> END

    continuation workflow: transcribe_follow_up -> revise_answer ->
                            prepare_coaching_response -> generate_coaching_audio -> END

Each node can short-circuit to END by setting ``state["error"]``, which keeps
the graph from calling the LLM or the local speech models again after a failure.
"""

from __future__ import annotations

import json
import os
from typing import List, Optional

from dotenv import load_dotenv
from langgraph.graph import END, StateGraph
from openai import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    OpenAI,
    RateLimitError,
)
from pydantic import ValidationError

import voice
from prompts import (
    REVISION_SYSTEM_PROMPT,
    SAR_SYSTEM_PROMPT,
    build_revision_user_prompt,
    build_sar_user_prompt,
)
from state import InterviewState, RevisionResult, SARAnalysis

load_dotenv()

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

SECTIONS = ("situation", "action", "result")
# Tie-break priority when scores are equal: personal action and impact matter most.
WEAKEST_TIE_PRIORITY = ("action", "result", "situation")

SECTION_KEYWORDS = {
    "situation": [
        "situation",
        "context",
        "background",
        "unclear",
        "challenge",
        "stakes",
        "matter",
        "why did that",
        "difficult about",
    ],
    "action": [
        "you do",
        "you personally",
        "your role",
        "steps",
        "approach",
        "decide",
        "decision",
        "why did you choose",
        "how did you",
    ],
    "result": [
        "result",
        "outcome",
        "impact",
        "change",
        "measure",
        "influence",
        "happen",
        "what came of",
    ],
}


class AgentError(Exception):
    """User-facing error for reasoning-layer (LLM/LangGraph) failures."""


# ---------------------------------------------------------------------------
# OpenAI client
# ---------------------------------------------------------------------------

_openai_client: Optional[OpenAI] = None


def _get_openai_client() -> OpenAI:
    global _openai_client
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        raise AgentError(
            "OpenAI API key is not configured. Set OPENAI_API_KEY in your .env file."
        )
    if _openai_client is None:
        _openai_client = OpenAI(api_key=api_key)
    return _openai_client


def _call_llm(system_prompt: str, user_prompt: str, max_tokens: int = 1200) -> str:
    """One chat completion in JSON mode. Returns the raw JSON string content."""

    client = _get_openai_client()
    try:
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            max_tokens=max_tokens,
            temperature=0.2,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
    except AuthenticationError as exc:
        raise AgentError(
            "OpenAI authentication failed. Check that OPENAI_API_KEY is valid."
        ) from exc
    except RateLimitError as exc:
        raise AgentError(
            "The reasoning service is temporarily rate-limited. Please wait and try again."
        ) from exc
    except APIConnectionError as exc:
        raise AgentError(
            "Could not reach the reasoning service. Check your network connection and try again."
        ) from exc
    except APIStatusError as exc:
        raise AgentError("The reasoning service failed to process this request.") from exc
    except Exception as exc:  # noqa: BLE001
        raise AgentError("An unexpected error occurred while reasoning about your answer.") from exc

    combined = (response.choices[0].message.content or "").strip()
    if not combined:
        raise AgentError("The reasoning service returned an empty response.")
    return combined


def _strip_json_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1] if "\n" in cleaned else cleaned.lstrip("`")
        if cleaned.endswith("```"):
            cleaned = cleaned[: -3]
    return cleaned.strip()


def call_llm_sar_analysis(interview_question: str, transcript: str) -> SARAnalysis:
    """One LLM call: SAR scoring, feedback, and a candidate follow-up question."""

    user_prompt = build_sar_user_prompt(interview_question, transcript)
    raw = _call_llm(SAR_SYSTEM_PROMPT, user_prompt, max_tokens=1400)
    cleaned = _strip_json_fences(raw)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise AgentError("Could not understand the analysis response. Please try again.") from exc
    try:
        return SARAnalysis.model_validate(data)
    except ValidationError as exc:
        raise AgentError("The analysis response was incomplete. Please try again.") from exc


def call_llm_revision(
    interview_question: str,
    original_transcript: str,
    situation_feedback: str,
    action_feedback: str,
    result_feedback: str,
    weakest_section: str,
    follow_up_question: str,
    follow_up_transcript: str,
) -> RevisionResult:
    """One LLM call: improved answer, improvements list, and coaching summary."""

    user_prompt = build_revision_user_prompt(
        interview_question=interview_question,
        original_transcript=original_transcript,
        situation_feedback=situation_feedback,
        action_feedback=action_feedback,
        result_feedback=result_feedback,
        weakest_section=weakest_section,
        follow_up_question=follow_up_question,
        follow_up_transcript=follow_up_transcript,
    )
    raw = _call_llm(REVISION_SYSTEM_PROMPT, user_prompt, max_tokens=1400)
    cleaned = _strip_json_fences(raw)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise AgentError("Could not understand the coaching response. Please try again.") from exc
    try:
        return RevisionResult.model_validate(data)
    except ValidationError as exc:
        raise AgentError("The coaching response was incomplete. Please try again.") from exc


# ---------------------------------------------------------------------------
# Deterministic adaptive logic (no LLM calls)
# ---------------------------------------------------------------------------


def determine_weakest_section(situation_score: int, action_score: int, result_score: int) -> str:
    """Pick the lowest-scoring section; ties break Action > Result > Situation."""

    scores = {"situation": situation_score, "action": action_score, "result": result_score}
    lowest = min(scores.values())
    for section in WEAKEST_TIE_PRIORITY:
        if scores[section] == lowest:
            return section
    return "action"


def follow_up_matches_section(question: str, section: str) -> bool:
    q = question.lower()
    return any(keyword in q for keyword in SECTION_KEYWORDS.get(section, []))


def build_fallback_question(section: str, missing_details: List[str]) -> str:
    detail = missing_details[0].strip().rstrip(".") if missing_details else ""
    if section == "situation":
        if detail:
            return f"You described the situation, but what about {detail.lower()}, and why did that make it especially challenging?"
        return "What made this situation especially difficult or unclear, and why did it matter?"
    if section == "action":
        if detail:
            return f"What did you personally do, specifically regarding {detail.lower()}?"
        return "What were the two or three specific steps you personally took, and why did you choose that approach?"
    if section == "result":
        if detail:
            return f"What was the measurable outcome, specifically {detail.lower()}?"
        return "What was the outcome of your actions, and what changed or what decision did your work influence?"
    return "Can you add more detail to strengthen your answer?"


# ---------------------------------------------------------------------------
# LangGraph nodes — initial workflow
# ---------------------------------------------------------------------------


def node_transcribe_initial_answer(state: InterviewState) -> dict:
    try:
        transcript = voice.transcribe_audio(state["initial_audio_path"])
    except voice.AudioProcessingError as exc:
        return {"error": str(exc)}

    duration = state.get("initial_duration_seconds", 0.0)
    return {
        "original_transcript": transcript,
        "duration_feedback": voice.get_duration_feedback(duration),
        "conversation_stage": "analyzing",
    }


def node_analyze_sar(state: InterviewState) -> dict:
    try:
        analysis = call_llm_sar_analysis(
            state["interview_question"], state["original_transcript"]
        )
    except AgentError as exc:
        return {"error": str(exc)}

    return {
        "situation": analysis.situation.extracted_content,
        "situation_score": analysis.situation.score,
        "situation_feedback": analysis.situation.feedback,
        "situation_strengths": analysis.situation.strengths,
        "situation_missing": analysis.situation.missing_details,
        "action": analysis.action.extracted_content,
        "action_score": analysis.action.score,
        "action_feedback": analysis.action.feedback,
        "action_strengths": analysis.action.strengths,
        "action_missing": analysis.action.missing_details,
        "result": analysis.result.extracted_content,
        "result_score": analysis.result.score,
        "result_feedback": analysis.result.feedback,
        "result_strengths": analysis.result.strengths,
        "result_missing": analysis.result.missing_details,
        "follow_up_question": analysis.follow_up_question,
    }


def node_select_weakest_section(state: InterviewState) -> dict:
    weakest = determine_weakest_section(
        state["situation_score"], state["action_score"], state["result_score"]
    )
    return {"weakest_section": weakest}


def node_prepare_follow_up(state: InterviewState) -> dict:
    weakest = state["weakest_section"]
    candidate = (state.get("follow_up_question") or "").strip()
    missing_key = f"{weakest}_missing"
    missing_details = state.get(missing_key, []) or []

    if candidate and follow_up_matches_section(candidate, weakest):
        question = candidate
    else:
        question = build_fallback_question(weakest, missing_details)

    return {"follow_up_question": question}


def build_spoken_feedback(state: InterviewState) -> str:
    """Deterministic, natural-sounding spoken feedback (no LLM call).

    Speaks each SAR score, names the weakest section, and ends with the
    targeted follow-up question so the whole coaching turn is voiced.
    """

    s = state.get("situation_score", 1)
    a = state.get("action_score", 1)
    r = state.get("result_score", 1)
    weakest = (state.get("weakest_section") or "").capitalize()
    question = state.get("follow_up_question", "")
    return (
        f"Here is your feedback. On Situation, you scored {s} out of 5. "
        f"On Action, {a} out of 5. And on Result, {r} out of 5. "
        f"Your weakest section is {weakest}, so let's focus there. {question}"
    )


def node_generate_follow_up_audio(state: InterviewState) -> dict:
    try:
        spoken = build_spoken_feedback(state)
        path = voice.text_to_speech(spoken, persona_id=state.get("interview_voice"))
    except voice.AudioProcessingError as exc:
        return {"error": str(exc)}
    return {"follow_up_audio_path": path, "conversation_stage": "awaiting_follow_up"}


# ---------------------------------------------------------------------------
# LangGraph nodes — continuation workflow
# ---------------------------------------------------------------------------


def node_transcribe_follow_up(state: InterviewState) -> dict:
    try:
        transcript = voice.transcribe_audio(state["follow_up_recording_path"])
    except voice.AudioProcessingError as exc:
        return {"error": str(exc)}
    return {"follow_up_transcript": transcript, "conversation_stage": "revising"}


def node_revise_answer(state: InterviewState) -> dict:
    try:
        revision = call_llm_revision(
            interview_question=state["interview_question"],
            original_transcript=state["original_transcript"],
            situation_feedback=state["situation_feedback"],
            action_feedback=state["action_feedback"],
            result_feedback=state["result_feedback"],
            weakest_section=state["weakest_section"],
            follow_up_question=state["follow_up_question"],
            follow_up_transcript=state["follow_up_transcript"],
        )
    except AgentError as exc:
        return {"error": str(exc)}

    return {
        "revised_answer": revision.revised_answer,
        "improvements": revision.improvements,
        "coaching_response": revision.coaching_response,
        "next_time_takeaway": revision.next_time_takeaway,
    }


def node_prepare_coaching_response(state: InterviewState) -> dict:
    coaching_text = voice.sanitize_for_speech(state.get("coaching_response", ""))
    if not coaching_text:
        return {"error": "No coaching response was generated. Please try again."}
    return {"coaching_response": coaching_text, "conversation_stage": "coaching"}


def node_generate_coaching_audio(state: InterviewState) -> dict:
    try:
        path = voice.text_to_speech(
            state["coaching_response"], persona_id=state.get("interview_voice")
        )
    except voice.AudioProcessingError as exc:
        return {"error": str(exc)}
    return {"coaching_audio_path": path, "conversation_stage": "complete"}


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------


def _route_if_ok(next_node: str):
    def _router(state: InterviewState) -> str:
        return "end" if state.get("error") else next_node

    return _router


def _build_initial_graph():
    graph = StateGraph(InterviewState)
    graph.add_node("transcribe_initial_answer", node_transcribe_initial_answer)
    graph.add_node("analyze_sar", node_analyze_sar)
    graph.add_node("select_weakest_section", node_select_weakest_section)
    graph.add_node("prepare_follow_up", node_prepare_follow_up)
    graph.add_node("generate_follow_up_audio", node_generate_follow_up_audio)

    graph.set_entry_point("transcribe_initial_answer")
    graph.add_conditional_edges(
        "transcribe_initial_answer", _route_if_ok("analyze_sar"), {"analyze_sar": "analyze_sar", "end": END}
    )
    graph.add_conditional_edges(
        "analyze_sar",
        _route_if_ok("select_weakest_section"),
        {"select_weakest_section": "select_weakest_section", "end": END},
    )
    graph.add_conditional_edges(
        "select_weakest_section",
        _route_if_ok("prepare_follow_up"),
        {"prepare_follow_up": "prepare_follow_up", "end": END},
    )
    graph.add_conditional_edges(
        "prepare_follow_up",
        _route_if_ok("generate_follow_up_audio"),
        {"generate_follow_up_audio": "generate_follow_up_audio", "end": END},
    )
    graph.add_edge("generate_follow_up_audio", END)
    return graph.compile()


def _build_continuation_graph():
    graph = StateGraph(InterviewState)
    graph.add_node("transcribe_follow_up", node_transcribe_follow_up)
    graph.add_node("revise_answer", node_revise_answer)
    graph.add_node("prepare_coaching_response", node_prepare_coaching_response)
    graph.add_node("generate_coaching_audio", node_generate_coaching_audio)

    graph.set_entry_point("transcribe_follow_up")
    graph.add_conditional_edges(
        "transcribe_follow_up", _route_if_ok("revise_answer"), {"revise_answer": "revise_answer", "end": END}
    )
    graph.add_conditional_edges(
        "revise_answer",
        _route_if_ok("prepare_coaching_response"),
        {"prepare_coaching_response": "prepare_coaching_response", "end": END},
    )
    graph.add_conditional_edges(
        "prepare_coaching_response",
        _route_if_ok("generate_coaching_audio"),
        {"generate_coaching_audio": "generate_coaching_audio", "end": END},
    )
    graph.add_edge("generate_coaching_audio", END)
    return graph.compile()


_initial_graph = None
_continuation_graph = None


def get_initial_workflow():
    global _initial_graph
    if _initial_graph is None:
        _initial_graph = _build_initial_graph()
    return _initial_graph


def get_continuation_workflow():
    global _continuation_graph
    if _continuation_graph is None:
        _continuation_graph = _build_continuation_graph()
    return _continuation_graph


# ---------------------------------------------------------------------------
# Public entry points used by app.py
# ---------------------------------------------------------------------------


def run_initial_workflow(
    interview_question: str,
    initial_audio_path: str,
    initial_duration_seconds: float,
    interview_voice: Optional[str] = None,
) -> InterviewState:
    initial_state: InterviewState = {
        "interview_question": interview_question,
        "interview_voice": interview_voice or voice.DEFAULT_PERSONA,
        "initial_audio_path": initial_audio_path,
        "initial_duration_seconds": initial_duration_seconds,
        "conversation_stage": "transcribing",
        "error": None,
    }
    result = get_initial_workflow().invoke(initial_state)
    return result


def run_continuation_workflow(
    state: InterviewState, follow_up_recording_path: str, follow_up_duration_seconds: float
) -> InterviewState:
    continuation_state: InterviewState = dict(state)
    continuation_state["follow_up_recording_path"] = follow_up_recording_path
    continuation_state["follow_up_duration_seconds"] = follow_up_duration_seconds
    continuation_state["conversation_stage"] = "transcribing_follow_up"
    continuation_state["error"] = None
    result = get_continuation_workflow().invoke(continuation_state)
    return result
