"""Stage 3: Validation, Role-Drift detection, and transparent fallback repairs."""

from __future__ import annotations

import re
from typing import Any

from models import (
    CLAMBER_CATEGORIES,
    UNCLEAR_CATEGORIES,
    PreCheckResult,
    PromptStatus,
)

# Patterns signaling tiny-model Role Drift (asking the user inside `suggested_prompts`).
ROLE_DRIFT_PATTERNS = (
    r"^what are you referring to\b",
    r"^who are you referring to\b",
    r"^which one are you referring to\b",
    r"^can you (please )?(provide|give|share|clarify) more (details|information|context)\b",
    r"^could you (please )?(provide|give|share|clarify) more (details|information|context)\b",
    r"^please (clarify|specify|provide more details)\b",
    r"^what do you mean by\b",
    r"^what does ['\"]?(this|that|it|he|she|they)['\"]? refer to\b",
    r"^who does ['\"]?(he|she|they)['\"]? refer to\b",
)


def is_role_drift_suggestion(text: str) -> bool:
    """Return True if a suggested prompt is actually a question directed at the user."""
    normalized = text.strip().lower()
    if not normalized:
        return True
    without_tag = re.sub(r"^\[[^\]]+\]\s*", "", normalized)
    return any(re.search(pattern, without_tag) for pattern in ROLE_DRIFT_PATTERNS)


def detect_validation_problems(parsed: dict[str, Any] | None) -> list[str]:
    """Identify JSON, schema, or Role-Drift issues that justify a 1x model retry."""
    if parsed is None:
        return ["Output was not valid JSON."]

    problems: list[str] = []
    status = str(parsed.get("status", "")).upper().strip()
    if status not in ("UNCLEAR", "INCOMPLETE", "COMPLETE"):
        problems.append(f"Invalid status '{status}'; must be UNCLEAR, INCOMPLETE, or COMPLETE.")

    category = str(parsed.get("clamber_category", "")).upper().strip()
    if category not in CLAMBER_CATEGORIES:
        problems.append(f"Invalid clamber_category '{category}'.")

    cq = parsed.get("clarifying_question")
    if status in ("UNCLEAR", "INCOMPLETE") and (not isinstance(cq, str) or not cq.strip()):
        problems.append("clarifying_question must be non-empty when status is UNCLEAR or INCOMPLETE.")

    suggestions = parsed.get("suggested_prompts")
    if status in ("UNCLEAR", "INCOMPLETE"):
        if not isinstance(suggestions, list) or len(suggestions) == 0:
            problems.append("suggested_prompts must contain 2 AI-ready prompt suggestions.")
        elif any(isinstance(s, str) and is_role_drift_suggestion(s) for s in suggestions):
            problems.append(
                "suggested_prompts contained a question directed at the user instead of an AI-ready prompt."
            )
    return problems


def _fallback_clarifying_question(
    status: PromptStatus,
    category: str,
    pronoun_hint: str | None,
) -> str:
    if category == "SEMANTIC" or pronoun_hint:
        target = f"'{pronoun_hint}'" if pronoun_hint else "your reference"
        return f"What specific topic, object, or context does {target} refer to?"
    fallbacks = {
        "LEXICAL": "Which specific meaning of the ambiguous term do you intend?",
        "UNFAMILIAR": "Could you clarify or define the specific entity or term you mentioned?",
        "CONTRADICTION": "Which of the conflicting requirements should take priority?",
        "WHO": "Who is the target audience or user for this request?",
        "WHEN": "Which specific time period, date, or year are you asking about?",
        "WHERE": "Which location, region, or starting point applies here?",
    }
    if category in fallbacks:
        return fallbacks[category]
    if status == "UNCLEAR":
        return "What specific subject or context is this prompt referring to?"
    return "What specific details (e.g., tech stack, audience, or output format) do you want included?"


def _fallback_suggested_prompts(original_prompt: str, category: str) -> list[str]:
    if category == "SEMANTIC":
        return [
            "Explain what [object/topic] is, including its main purpose and how it works in simple terms.",
            "Provide a clear overview of [topic] for a [beginner/developer] audience, with 2 concrete examples.",
        ]
    clean = original_prompt.strip().rstrip(".?")
    return [
        f"{clean} for [target audience], formatted as [step-by-step guide / code / table] with clear examples.",
        f"Act as an expert in [domain]. {clean} using [specific tool/constraints] and explain key decisions.",
    ]


def validate_and_repair(
    parsed: dict[str, Any] | None,
    parse_note: str | None,
    original_prompt: str,
    pre: PreCheckResult,
) -> tuple[PromptStatus, str, list[str], str | None, list[str], list[str]]:
    """Normalize tiny-model JSON and transparently log every Python repair."""
    repairs: list[str] = []
    if parse_note:
        repairs.append(f"json:{parse_note}")

    data = parsed if isinstance(parsed, dict) else {}

    # 1. Status & CLAMBER category
    raw_status = str(data.get("status", "")).upper().strip()
    raw_cat = str(data.get("clamber_category", "")).upper().strip()

    if raw_cat in CLAMBER_CATEGORIES:
        category = raw_cat
    else:
        if raw_status == "COMPLETE":
            category = "NONE"
        elif pre.unresolved_pronoun_hint or raw_status == "UNCLEAR":
            category = "SEMANTIC"
        else:
            category = "WHAT"
        repairs.append(f"clamber_category:defaulted_to_{category}")

    if raw_status in ("UNCLEAR", "INCOMPLETE", "COMPLETE"):
        status: PromptStatus = raw_status  # type: ignore[assignment]
    else:
        if category == "NONE":
            status = "COMPLETE"
        elif category in UNCLEAR_CATEGORIES:
            status = "UNCLEAR"
        else:
            status = "INCOMPLETE"
        repairs.append(f"status:inferred_{status}")

    if status == "COMPLETE" and category != "NONE":
        category = "NONE"
        repairs.append("clamber_category:aligned_to_NONE_for_COMPLETE")
    elif status in ("UNCLEAR", "INCOMPLETE") and category == "NONE":
        category = "SEMANTIC" if status == "UNCLEAR" else "WHAT"
        repairs.append(f"clamber_category:aligned_to_{category}")

    # 2. Issues
    raw_issues = data.get("issues")
    issues = (
        [str(x).strip() for x in raw_issues if isinstance(x, str) and x.strip()][:4]
        if isinstance(raw_issues, list)
        else []
    )
    if status == "COMPLETE":
        issues = []
    elif not issues:
        issues = [f"Missing or ambiguous details ({category})."]
        repairs.append("issues:added_fallback_reason")

    # 3. Clarifying question
    raw_cq = data.get("clarifying_question")
    clarifying_question = raw_cq.strip() if isinstance(raw_cq, str) and raw_cq.strip() else None
    if status == "COMPLETE":
        if clarifying_question is not None:
            clarifying_question = None
            repairs.append("clarifying_question:cleared_for_COMPLETE")
    elif clarifying_question is None:
        clarifying_question = _fallback_clarifying_question(
            status, category, pre.unresolved_pronoun_hint
        )
        repairs.append("clarifying_question:filled_null_generation_error")

    # 4. Suggested prompts
    raw_sugg = data.get("suggested_prompts")
    valid_suggestions: list[str] = []
    drifted_count = 0
    if isinstance(raw_sugg, list):
        for item in raw_sugg:
            if not isinstance(item, str) or not item.strip():
                continue
            if is_role_drift_suggestion(item):
                drifted_count += 1
            else:
                valid_suggestions.append(item.strip())

    if status == "COMPLETE":
        suggested_prompts = valid_suggestions[:1]
    else:
        if drifted_count > 0:
            repairs.append(f"suggested_prompts:filtered_{drifted_count}_role_drift_item(s)")
        if not valid_suggestions:
            suggested_prompts = _fallback_suggested_prompts(original_prompt, category)
            repairs.append("suggested_prompts:replaced_with_template_fallback")
        else:
            suggested_prompts = valid_suggestions[:3]

    return status, category, issues, clarifying_question, suggested_prompts, repairs
