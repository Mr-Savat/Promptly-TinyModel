"""Offline unit tests and live balanced sanity-check benchmark for test-tinyai.

Usage:
  python test-tinyai/test_cases.py             # Offline unit tests only (always runs)
  python test-tinyai/test_cases.py --live      # Balanced live sanity check on Atomic Chat
  python test-tinyai/test_cases.py --compare   # Zero-Shot vs Few-Shot comparison + results.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from local_llm import DEFAULT_BASE_URL, LocalLlmClient, LocalLlmError, parse_json_safely
from models import PromptMode
from pipeline import analyze_prompt, refine_with_answer
from precheck import pre_check
from validator import is_role_drift_suggestion, validate_and_repair

BASE_DIR = Path(__file__).resolve().parent
CASES_PATH = BASE_DIR / "benchmark_cases.json"
RESULTS_PATH = BASE_DIR / "results.jsonl"


@dataclass(frozen=True)
class BenchmarkCase:
    id: str
    prompt: str
    expected_ambiguous: bool  # True = Ambiguous (UNCLEAR/INCOMPLETE), False = COMPLETE
    acceptable_statuses: tuple[str, ...]
    clamber_note: str


@dataclass(frozen=True)
class GreetingCase:
    id: str
    prompt: str
    expected_statuses: tuple[str, ...]
    note: str


def load_benchmark_data(
    path: Path = CASES_PATH,
) -> tuple[list[str], list[GreetingCase], list[BenchmarkCase]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    invalid_cases = list(data["invalid_cases"])
    greeting_cases = [
        GreetingCase(
            id=item["id"],
            prompt=item["prompt"],
            expected_statuses=tuple(item["expected_statuses"]),
            note=item["note"],
        )
        for item in data.get("greeting_cases", [])
    ]
    balanced_cases = [
        BenchmarkCase(
            id=item["id"],
            prompt=item["prompt"],
            expected_ambiguous=bool(item["expected_ambiguous"]),
            acceptable_statuses=tuple(item["acceptable_statuses"]),
            clamber_note=item["clamber_note"],
        )
        for item in data["balanced_cases"]
    ]
    return invalid_cases, greeting_cases, balanced_cases


INVALID_CASES, GREETING_CASES, BALANCED_CASES = load_benchmark_data()


# ---------------------------------------------------------------------------
# 1. Offline Unit Tests (Always Runnable Without Atomic Chat)
# ---------------------------------------------------------------------------

def run_offline_unit_tests() -> None:
    print("Running offline unit tests...")

    # Stage 1: True INVALID cases
    for bad in INVALID_CASES:
        res = pre_check(bad)
        assert res.is_invalid, f"Expected INVALID for {bad!r}"

    # Stage 1: False-positive protection on short valid tech terms
    for valid_short in ("SQL", "CSS", "npm", "API", "JWT", "MCP", "Python", "Docker"):
        res = pre_check(valid_short)
        assert not res.is_invalid, f"False positive INVALID on valid term {valid_short!r}"

    # Stage 1: Pronoun detection catches unresolved pronouns
    assert pre_check("what is that?").unresolved_pronoun_hint == "that"
    assert pre_check("fix it").unresolved_pronoun_hint == "it"

    # Stage 1: False-positive protection on clear technical prompts with pronouns
    assert pre_check("Explain how it works in Python asyncio").unresolved_pronoun_hint is None
    assert pre_check("Write a Python script that reads a CSV file").unresolved_pronoun_hint is None

    # Stage 3: Role drift detection catches user-directed questions in suggested_prompts
    assert is_role_drift_suggestion("What are you referring to?")
    assert is_role_drift_suggestion("[topic] What are you referring to?")
    assert is_role_drift_suggestion("Can you provide more details about 'that'?")
    assert not is_role_drift_suggestion(
        "Explain what [object/topic] is, its purpose, and how it works in simple terms."
    )

    # Stage 3: Transparent repair of the exact failure Qwen2.5-3B produced earlier
    bad_qwen_payload = {
        "status": "UNCLEAR",
        "issues": ["missing reference or context"],
        "clarifying_question": None,
        "suggested_prompts": [
            "[topic] What are you referring to?",
            "Can you provide more details about 'that'?",
        ],
    }
    pre = pre_check("What is that?")
    status, cat, issues, cq, suggs, repairs = validate_and_repair(
        bad_qwen_payload, None, "What is that?", pre
    )
    assert status == "UNCLEAR"
    assert cat == "SEMANTIC"
    assert cq is not None and len(cq) > 10
    assert len(suggs) >= 1 and not any(is_role_drift_suggestion(s) for s in suggs)
    assert any("clarifying_question" in r for r in repairs)
    assert any("suggested_prompts" in r for r in repairs)

    # JSON parser: truncated JSON recovery
    truncated = '{"status": "INCOMPLETE", "clamber_category": "WHAT", "issues": ["missing stack"'
    parsed, note = parse_json_safely(truncated)
    assert parsed is not None and parsed["status"] == "INCOMPLETE"
    assert note == "recovered_truncated_json"

    print(
        f"[OK] All offline unit tests passed "
        f"({len(INVALID_CASES)} invalid + {len(BALANCED_CASES)} balanced cases loaded)."
    )


# ---------------------------------------------------------------------------
# 2. Live Balanced Sanity Check & Zero-Shot vs Few-Shot Comparison
# ---------------------------------------------------------------------------

def evaluate_mode(
    client: LocalLlmClient,
    mode: PromptMode,
    *,
    log_path: Path | None,
) -> dict:
    amb_total = amb_hits = cmp_total = cmp_hits = 0
    retries = repaired_cases = 0
    latencies: list[int] = []

    print(f"\n--- Evaluating mode={mode} on {len(BALANCED_CASES)} balanced cases ---")
    for case in BALANCED_CASES:
        res = analyze_prompt(case.prompt, client, mode=mode)
        latencies.append(res.latency_ms)
        if res.retried:
            retries += 1
        if res.repairs:
            repaired_cases += 1

        is_hit = res.clamber_is_ambiguous == case.expected_ambiguous
        if case.expected_ambiguous:
            amb_total += 1
            amb_hits += int(is_hit)
        else:
            cmp_total += 1
            cmp_hits += int(is_hit)

        mark = "PASS" if is_hit else "MISS"
        extra = (" [RETRIED]" if res.retried else "") + (
            f" [REPAIRED:{len(res.repairs)}]" if res.repairs else ""
        )
        print(
            f"  [{mark}] {case.id} | got={res.status}/{res.clamber_category} "
            f"(expected={'AMBIG' if case.expected_ambiguous else 'COMPLETE'}) "
            f"| {res.latency_ms}ms{extra}"
        )

        if log_path is not None:
            record = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "source": "benchmark",
                "case_id": case.id,
                "expected_ambiguous": case.expected_ambiguous,
                "clamber_note": case.clamber_note,
                "hit": is_hit,
                **res.to_dict(),
            }
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {
        "mode": mode,
        "amb_hits": amb_hits,
        "amb_total": amb_total,
        "cmp_hits": cmp_hits,
        "cmp_total": cmp_total,
        "overall_hits": amb_hits + cmp_hits,
        "overall_total": amb_total + cmp_total,
        "retries": retries,
        "repaired_cases": repaired_cases,
        "avg_ms": int(round(sum(latencies) / max(1, len(latencies)))),
    }


def run_greeting_checks(client: LocalLlmClient, mode: PromptMode) -> tuple[int, int]:
    print(f"\n--- Testing Greeting / Small-Talk Handling (mode={mode}) ---")
    passed = 0
    for case in GREETING_CASES:
        res = analyze_prompt(case.prompt, client, mode=mode)
        ok = res.status in case.expected_statuses
        passed += int(ok)
        mark = "PASS" if ok else "MISS"
        print(
            f"  [{mark}] {case.id} | prompt={case.prompt!r} -> "
            f"got={res.status}/{res.clamber_category} | {res.latency_ms}ms"
        )
    return passed, len(GREETING_CASES)


def run_live_suite(client: LocalLlmClient, mode: PromptMode, *, compare: bool) -> int:
    try:
        model = client.detect_loaded_model()
    except LocalLlmError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    print(f"Connected to Atomic Chat ({client.base_url}) | Model: {model}")

    for bad in ("", "dklgdjglj", "???"):
        res = analyze_prompt(bad, client, mode=mode)
        assert res.status == "INVALID", f"Expected INVALID for {bad!r}"
    print("[OK] 3/3 INVALID pre-check cases handled in 0ms without calling LLM.")

    greet_pass, greet_total = run_greeting_checks(client, mode)
    print(f"Greeting / small-talk check: {greet_pass}/{greet_total} passed.")

    modes: list[PromptMode] = ["zero-shot", "few-shot"] if compare else [mode]
    summaries = [evaluate_mode(client, m, log_path=RESULTS_PATH) for m in modes]

    print("\n--- Testing Stage 4 Follow-Up Refinement ---")
    refined = refine_with_answer(
        "what is that?",
        "What specific topic or concept does 'that' refer to?",
        "I mean Python recursion for a beginner computer science student",
        client,
    )
    print("  Original : 'what is that?'")
    print("  Answer   : 'I mean Python recursion for a beginner computer science student'")
    print(f"  Refined  : {refined.final_prompt}")
    print(f"  Latency  : {refined.latency_ms}ms | Repaired: {refined.repaired}")

    print("\n" + "=" * 78)
    print("Small Balanced Sanity-Check Summary (CLAMBER-style Acc@1 vs Acc@0)")
    print("=" * 78)
    print(
        f"{'Mode':<12} {'Ambig (Acc@1)':<16} {'Complete (Acc@0)':<18} "
        f"{'Overall':<12} {'Retries':<9} {'Repairs':<9} {'Avg ms':<8}"
    )
    print("-" * 78)
    for s in summaries:
        amb_str = f"{s['amb_hits']}/{s['amb_total']} ({100 * s['amb_hits'] // s['amb_total']}%)"
        cmp_str = f"{s['cmp_hits']}/{s['cmp_total']} ({100 * s['cmp_hits'] // s['cmp_total']}%)"
        ov_str = f"{s['overall_hits']}/{s['overall_total']} ({100 * s['overall_hits'] // s['overall_total']}%)"
        print(
            f"{s['mode']:<12} {amb_str:<16} {cmp_str:<18} "
            f"{ov_str:<12} {s['retries']:<9} {s['repaired_cases']:<9} {s['avg_ms']:<8}"
        )
    print("=" * 78)
    print(f"Full raw & repaired records saved to: {RESULTS_PATH}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run offline unit tests or live CLAMBER sanity checks for test-tinyai."
    )
    parser.add_argument("--live", action="store_true", help="Run balanced live sanity check")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run Zero-Shot vs Few-Shot comparison on Atomic Chat and log to results.jsonl",
    )
    parser.add_argument(
        "--mode",
        choices=["zero-shot", "few-shot"],
        default="few-shot",
        help="Mode used with --live (default: few-shot)",
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    run_offline_unit_tests()

    if args.live or args.compare:
        client = LocalLlmClient(base_url=args.base_url, model=args.model)
        return run_live_suite(client, args.mode, compare=args.compare)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
