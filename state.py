"""Typed agent state and Pydantic models for SAR Coach."""

from __future__ import annotations

from typing import List, Optional, TypedDict

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Pydantic models for structured LLM output
# ---------------------------------------------------------------------------


class SARSection(BaseModel):
    """A single Situation/Action/Result evaluation section."""

    extracted_content: str = Field(default="")
    score: int = Field(ge=1, le=5)
    feedback: str = Field(default="")
    strengths: List[str] = Field(default_factory=list)
    missing_details: List[str] = Field(default_factory=list)

    @field_validator("strengths", "missing_details", mode="before")
    @classmethod
    def _coerce_str_list(cls, value: object) -> List[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        return list(value)


class SARAnalysis(BaseModel):
    """Full structured response from the initial SAR analysis call."""

    situation: SARSection
    action: SARSection
    result: SARSection
    follow_up_question: str = Field(default="")


class RevisionResult(BaseModel):
    """Structured response from the revision + coaching call."""

    revised_answer: str
    improvements: List[str] = Field(default_factory=list)
    coaching_response: str
    next_time_takeaway: str

    @field_validator("improvements", mode="before")
    @classmethod
    def _coerce_improvements(cls, value: object) -> List[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        return list(value)


# ---------------------------------------------------------------------------
# LangGraph agent state
# ---------------------------------------------------------------------------


class InterviewState(TypedDict, total=False):
    """Shared state threaded through both LangGraph workflows."""

    interview_question: str
    interview_voice: str

    # Initial answer
    initial_audio_path: str
    original_transcript: str
    initial_duration_seconds: float
    duration_feedback: str

    # SAR analysis
    situation: str
    action: str
    result: str
    situation_score: int
    action_score: int
    result_score: int
    situation_feedback: str
    action_feedback: str
    result_feedback: str
    situation_missing: List[str]
    action_missing: List[str]
    result_missing: List[str]
    situation_strengths: List[str]
    action_strengths: List[str]
    result_strengths: List[str]
    weakest_section: str

    # Follow-up
    follow_up_question: str
    follow_up_audio_path: str
    follow_up_recording_path: str
    follow_up_transcript: str
    follow_up_duration_seconds: float

    # Revision / coaching
    revised_answer: str
    improvements: List[str]
    coaching_response: str
    coaching_audio_path: str
    next_time_takeaway: str

    # Control
    conversation_stage: str
    error: Optional[str]
