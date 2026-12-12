"""Main 4-stage Prompt Refinement pipeline orchestrator (analyze + refine)."""

from __future__ import annotations

from local_llm import LocalLlmClient, parse_json_safely
from models import AnalysisResult, PromptMode, RefinementResult
from precheck import pre_check
from prompts import REFINE_SYSTEM_PROMPT, build_system_prompt, build_user_message
from validator import detect_validation_problems, validate_and_repair


def analyze_prompt(
    prompt: str,
    client: LocalLlmClient,
    *,
    mode: PromptMode = "few-shot",
    allow_retry: bool = True,
) -> AnalysisResult:
    """Run Stages 1-3: Pre-Check -> Local Tiny Model -> Retry & Transparent Repair."""
    # Stage 1: Deterministic Pre-Check (0 ms)
    pre = pre_check(prompt)
    if pre.is_invalid:
        return AnalysisResult(
            original_prompt=prompt,
            mode=mode,
            status="INVALID",
            clamber_is_ambiguous=True,
            clamber_category="NONE",
            issues=[pre.invalid_reason or "Invalid prompt input."],
            clarifying_question="Please enter a real question or task you want an AI to help with.",
            suggested_prompts=[
                "Explain [topic] in simple terms with one practical example.",
                "Build a [language/framework] script that [specific task] and handles errors.",
            ],
            model="python-precheck",
            latency_ms=0,
        )

    # Stage 2: Stateless Local Tiny Model Call
    system_prompt = build_system_prompt(mode)
    user_message = build_user_message(prompt, pre)

    llm_resp = client.chat_completion(
        system_prompt,
        user_message,
        temperature=0.1,
        expect_json=True,
    )
    total_latency = llm_resp.latency_ms
    raw_output = llm_resp.content
    retry_output: str | None = None
    retried = False

    # Stage 3: Validate -> 1x Self-Correction Retry -> Transparent Repair
    parsed, parse_note = parse_json_safely(raw_output)
    problems = detect_validation_problems(parsed)

    if allow_retry and problems:
        retried = True
        correction_msg = (
            f"{user_message}\n\n"
            "Your previous JSON response had these issues:\n"
            + "\n".join(f"- {p}" for p in problems)
            + "\n\nFix them and return ONLY valid JSON. Remember: "
            "clarifying_question asks the USER; suggested_prompts are improved prompts the USER sends to an AI."
        )
        retry_resp = client.chat_completion(
            system_prompt,
            correction_msg,
            temperature=0.1,
            expect_json=True,
        )
        total_latency += retry_resp.latency_ms
        retry_output = retry_resp.content
        retry_parsed, retry_note = parse_json_safely(retry_output)
        if retry_parsed is not None:
            parsed = retry_parsed
            parse_note = retry_note

    status, category, issues, clarifying_question, suggested_prompts, repairs = (
        validate_and_repair(parsed, parse_note, prompt, pre)
    )

    return AnalysisResult(
        original_prompt=prompt,
        mode=mode,
        status=status,
        clamber_is_ambiguous=(status != "COMPLETE"),
        clamber_category=category,
        issues=issues,
        clarifying_question=clarifying_question,
        suggested_prompts=suggested_prompts,
        model=llm_resp.model,
        latency_ms=total_latency,
        used_json_mode=llm_resp.used_json_mode,
        retried=retried,
        repairs=repairs,
        raw_model_output=raw_output,
        retry_model_output=retry_output,
    )


def refine_with_answer(
    original_prompt: str,
    clarifying_question: str,
    user_answer: str,
    client: LocalLlmClient,
) -> RefinementResult:
    """Stage 4: Rewrite original prompt + user clarification into one final AI prompt."""
    user_msg = (
        f"Original prompt: <user_prompt>{original_prompt.strip()}</user_prompt>\n"
        f"User clarification: {user_answer.strip()}\n\n"
        "Rewrite into ONE clear, ready-to-use AI prompt. Return ONLY valid JSON with key 'final_prompt'."
    )
    resp = client.chat_completion(
        REFINE_SYSTEM_PROMPT,
        user_msg,
        temperature=0.2,
        max_tokens=300,
        expect_json=True,
    )
    parsed, _ = parse_json_safely(resp.content)
    repaired = False
    final_prompt = ""
    if isinstance(parsed, dict) and isinstance(parsed.get("final_prompt"), str):
        final_prompt = parsed["final_prompt"].strip()

    if not final_prompt:
        repaired = True
        final_prompt = (
            f"{original_prompt.strip()} (Context: {user_answer.strip()}). "
            "Provide a clear, structured response with concrete examples."
        )

    return RefinementResult(
        original_prompt=original_prompt,
        clarifying_question=clarifying_question,
        user_answer=user_answer,
        final_prompt=final_prompt,
        model=resp.model,
        latency_ms=resp.latency_ms,
        repaired=repaired,
    )
