"""Shared data structures and CLAMBER taxonomy constants for test-tinyai."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

PromptStatus = Literal["INVALID", "UNCLEAR", "INCOMPLETE", "COMPLETE"]
PromptMode = Literal["zero-shot", "few-shot"]

# CLAMBER 8 ambiguity categories + NONE for unambiguous prompt
CLAMBER_CATEGORIES = (
    "UNFAMILIAR",
    "CONTRADICTION",
    "LEXICAL",
    "SEMANTIC",
    "WHO",
    "WHEN",
    "WHERE",
    "WHAT",
    "NONE",
)

UNCLEAR_CATEGORIES = {"UNFAMILIAR", "CONTRADICTION", "LEXICAL", "SEMANTIC"}
INCOMPLETE_CATEGORIES = {"WHO", "WHEN", "WHERE", "WHAT"}


@dataclass
class PreCheckResult:
    is_invalid: bool
    invalid_reason: str | None = None
    unresolved_pronoun_hint: str | None = None
    word_count: int = 0


@dataclass
class AnalysisResult:
    original_prompt: str
    mode: PromptMode
    status: PromptStatus
    clamber_is_ambiguous: bool
    clamber_category: str
    issues: list[str]
    clarifying_question: str | None
    suggested_prompts: list[str]
    model: str
    latency_ms: int
    used_json_mode: bool = False
    retried: bool = False
    repairs: list[str] = field(default_factory=list)
    raw_model_output: str | None = None
    retry_model_output: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RefinementResult:
    original_prompt: str
    clarifying_question: str
    user_answer: str
    final_prompt: str
    model: str
    latency_ms: int
    repaired: bool = False
