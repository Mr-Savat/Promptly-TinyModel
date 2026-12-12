"""Interactive English CLI for testing Promptly's CLAMBER Hybrid Core Logic
against a local tiny model (Qwen2.5-3B via Atomic Chat).

Usage:
  python test-tinyai/cli.py
  python test-tinyai/cli.py --mode zero-shot --show-raw --log
  python test-tinyai/cli.py --demo
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from local_llm import DEFAULT_BASE_URL, LocalLlmClient, LocalLlmError
from models import AnalysisResult, PromptMode
from pipeline import analyze_prompt, refine_with_answer

DEFAULT_LOG_PATH = Path(__file__).resolve().parent / "results.jsonl"

DEMO_PROMPTS = [
    "what is that?",
    "let's do with CLI script python first",
    "build a login page",
    "dklgdjglj",
    (
        "Write a React TypeScript login form component using Tailwind CSS with email "
        "and password validation, loading spinner, and error message display."
    ),
]


def append_jsonl(path: Path, record: dict) -> None:
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **record,
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def print_result(result: AnalysisResult, *, show_raw: bool = False) -> None:
    bar = "=" * 72
    print(f"\n{bar}")
    status_tag = f"[{result.status}]"
    clamber_label = "Ambiguous" if result.clamber_is_ambiguous else "Unambiguous"
    flags: list[str] = []
    if result.retried:
        flags.append("[RETRIED]")
    if result.repairs:
        flags.append("[REPAIRED]")
    flag_str = f" {' '.join(flags)}" if flags else ""

    print(
        f"Status:   {status_tag}  (CLAMBER: {clamber_label} / {result.clamber_category}){flag_str}"
    )
    print(
        f"Model:    {result.model} | Mode: {result.mode} | "
        f"Latency: {result.latency_ms}ms | JSON mode: {result.used_json_mode}"
    )

    if result.issues:
        print("\nIssues Detected:")
        for issue in result.issues:
            print(f"  - {issue}")

    if result.clarifying_question:
        repaired_tag = (
            " [repaired]"
            if any(r.startswith("clarifying_question:") for r in result.repairs)
            else ""
        )
        print(f"\nClarifying Question{repaired_tag}:")
        print(f"  {result.clarifying_question}")

    if result.suggested_prompts:
        repaired_tag = (
            " [repaired]"
            if any(r.startswith("suggested_prompts:") for r in result.repairs)
            else ""
        )
        print(f"\nSuggested Prompts (Ready to send to an AI){repaired_tag}:")
        for idx, suggestion in enumerate(result.suggested_prompts, start=1):
            print(f"  {idx}. {suggestion}")
    elif result.status == "COMPLETE":
        print("\nResult: Prompt is clear and complete. Ready to use as-is.")

    if result.repairs:
        print("\nPython Guardrail Repairs:")
        for item in result.repairs:
            print(f"  * {item}")

    if show_raw and result.raw_model_output:
        print("\n--- Raw Tiny Model Output (Attempt 1) ---")
        print(result.raw_model_output)
        if result.retry_model_output:
            print("\n--- Raw Tiny Model Output (Retry Attempt 2) ---")
            print(result.retry_model_output)

    print(bar)


def run_demo(
    client: LocalLlmClient,
    *,
    mode: PromptMode,
    show_raw: bool,
    log_path: Path | None,
) -> int:
    print(f"Running Promptly Tiny-Model Demo ({len(DEMO_PROMPTS)} prompts, mode={mode})...")
    for idx, prompt in enumerate(DEMO_PROMPTS, start=1):
        print(f"\n>>> Demo {idx}/{len(DEMO_PROMPTS)}: {prompt!r}")
        try:
            res = analyze_prompt(prompt, client, mode=mode)
        except LocalLlmError as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 1
        print_result(res, show_raw=show_raw)
        if log_path:
            append_jsonl(log_path, {"source": "demo", **res.to_dict()})
    return 0


def run_interactive(
    client: LocalLlmClient,
    *,
    mode: PromptMode,
    show_raw: bool,
    log_path: Path | None,
) -> int:
    print("=" * 72)
    print("Promptly Tiny-AI CLI (CLAMBER-Based Prompt Refinement Study)")
    print(f"Server: {client.base_url} | Mode: {mode}")
    try:
        loaded = client.detect_loaded_model()
        print(f"Loaded Model: {loaded}")
    except LocalLlmError as exc:
        print(f"[WARNING] {exc}")
        print("You can still test Stage 1 INVALID checks, or load a model in Atomic Chat.")
    print("Type any prompt and press Enter. Type 'exit' or 'quit' to stop.")
    print("=" * 72)

    while True:
        try:
            user_prompt = input("\nPrompt > ")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting Promptly CLI.")
            return 0

        if user_prompt.strip().lower() in {"exit", "quit", ":q"}:
            print("Goodbye.")
            return 0

        try:
            res = analyze_prompt(user_prompt, client, mode=mode)
        except LocalLlmError as exc:
            print(f"\n[ERROR] {exc}")
            continue

        print_result(res, show_raw=show_raw)

        record = {"source": "interactive", **res.to_dict()}

        # Stage 4: Optional interactive follow-up when prompt needs clarification
        if res.status in ("UNCLEAR", "INCOMPLETE") and res.clarifying_question:
            try:
                answer = input("Your answer to refine (or press Enter to skip): ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting Promptly CLI.")
                return 0

            if answer:
                try:
                    refined = refine_with_answer(
                        res.original_prompt,
                        res.clarifying_question,
                        answer,
                        client,
                    )
                    tag = " [repaired]" if refined.repaired else ""
                    print(f"\nFinal Refined Prompt{tag} ({refined.latency_ms}ms):")
                    print(f"  {refined.final_prompt}")
                    record["follow_up"] = {
                        "user_answer": answer,
                        "final_prompt": refined.final_prompt,
                        "latency_ms": refined.latency_ms,
                        "repaired": refined.repaired,
                    }
                except LocalLlmError as exc:
                    print(f"[ERROR] Could not refine with follow-up answer: {exc}")

        if log_path:
            append_jsonl(log_path, record)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Promptly Tiny Local Model Prompt Refinement CLI (CLAMBER-based)."
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"Local OpenAI-compatible API URL (default: {DEFAULT_BASE_URL})",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Explicit model ID (default: auto-detect from /v1/models)",
    )
    parser.add_argument(
        "--mode",
        choices=["zero-shot", "few-shot"],
        default="few-shot",
        help="Prompting mode for the tiny model (default: few-shot)",
    )
    parser.add_argument(
        "--show-raw",
        action="store_true",
        help="Print raw model output alongside validated result",
    )
    parser.add_argument(
        "--log",
        action="store_true",
        help=f"Append results to {DEFAULT_LOG_PATH.name}",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run built-in demo prompts non-interactively",
    )
    args = parser.parse_args()

    client = LocalLlmClient(base_url=args.base_url, model=args.model)
    log_path = DEFAULT_LOG_PATH if args.log else None

    if args.demo:
        return run_demo(client, mode=args.mode, show_raw=args.show_raw, log_path=log_path)
    return run_interactive(client, mode=args.mode, show_raw=args.show_raw, log_path=log_path)


if __name__ == "__main__":
    raise SystemExit(main())
