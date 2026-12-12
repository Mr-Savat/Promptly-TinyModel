# Promptly Tiny-AI Core Logic Study (`test-tinyai/`)

A standalone Python CLI and experiment harness studying **how a tiny local LLM (`Qwen2.5-3B-Instruct` via Atomic Chat)** identifies ambiguous prompts, asks clarifying questions, and refines user prompts — grounded in the **CLAMBER** taxonomy (`arXiv:2405.12063v2`).

## File Structure

| File | Role |
| :--- | :--- |
| `models.py` | Shared types, CLAMBER categories, and dataclasses (`PreCheckResult`, `AnalysisResult`, `RefinementResult`). |
| `prompts.py` | CLAMBER system prompts (including greeting/small-talk handling), 4 few-shot examples, and Stage 4 rewrite prompt. |
| `precheck.py` | **Stage 1 (0 ms):** Empty/gibberish filter, 59-term IT acronym whitelist (`KNOWN_SHORT_TERMS`), and pronoun hint detector. |
| `validator.py` | **Stage 3:** Validation checks, Role Drift detector, and transparent fallback repairs (always flagged `[REPAIRED]`). |
| `pipeline.py` | **Stages 1–4 Orchestrator:** `analyze_prompt()` (with 1x self-correction retry) and `refine_with_answer()`. |
| `local_llm.py` | Standard-library OpenAI-compatible HTTP client for Atomic Chat (`127.0.0.1:1337/v1`) and truncated JSON recovery. |
| `cli.py` | Interactive English CLI and `--demo` runner. |
| `benchmark_cases.json` | Curated dataset: 5 invalid inputs, 3 greeting/small-talk checks, and 16 balanced CLAMBER cases (8 Ambiguous + 8 Complete). |
| `test_cases.py` | Offline unit tests + `--live` / `--compare` benchmark runner (`results.jsonl`). |

## Requirements & Environment Policy

* **Python 3.10+** (uses only Python standard library — **zero external pip packages required**).
* **Virtual Environment Policy:** If external packages (such as `rich` or `openai`) are ever added later, isolate them in a local virtual environment:
  ```powershell
  python -m venv test-tinyai\.venv
  .\test-tinyai\.venv\Scripts\Activate.ps1
  ```
* **Atomic Chat** running locally (`http://127.0.0.1:1337/v1`) with `Qwen/qwen2_5-3b-instruct-q4_k_m` loaded.

## Quick Start

### 1. Run Offline Unit Tests (no Atomic Chat needed)

Tests Stage 1 pre-checks (including false-positive guards for `"SQL"`, `"CSS"`, `"npm"`, `"Explain how it works in Python asyncio"`), Stage 3 Role Drift / null-question repairs, and truncated JSON recovery:

```powershell
python test-tinyai/test_cases.py
```

### 2. Run Live Sanity Check or Zero-Shot vs. Few-Shot Comparison (on `Qwen2.5-3B`)

Evaluates **3 Greeting/Small-Talk** checks plus **8 Ambiguous** (`Acc@1`) and **8 Complete/Unambiguous** (`Acc@0`) prompts, saving raw + repaired outputs to `test-tinyai/results.jsonl`:

```powershell
python test-tinyai/test_cases.py --live
python test-tinyai/test_cases.py --compare
```

### 3. Run Interactive English CLI

```powershell
python test-tinyai/cli.py --show-raw --log
```

* Type any prompt (e.g., `what is that?`, `hi`, `build a login page`, or a complete prompt) and press **Enter**.
* When a prompt is `UNCLEAR` or `INCOMPLETE`, you can optionally type an answer to refine it further (Stage 4), or press **Enter** to skip.
* Run `--demo` to step through 5 curated examples non-interactively:
  ```powershell
  python test-tinyai/cli.py --demo --show-raw
  ```

## Architecture & Transparency

| Stage | File / Function | Responsibility |
| :--- | :--- | :--- |
| **Stage 1** | `precheck.py` / `pre_check()` | Fast 0 ms `INVALID` filter (empty/gibberish) + conservative unresolved-pronoun hint (`that`/`it`). |
| **Stage 2** | `local_llm.py` / `LocalLlmClient` | Stateless call to Atomic Chat (`temperature=0.1`, `response_format: json_object` probe, `timeout=60s`). |
| **Stage 3** | `validator.py` / `validate_and_repair()` | Detects JSON errors, `null` questions, or Role Drift; runs **1x self-correction retry** with `Qwen2.5-3B` before applying any Python fallback (always flagged `[REPAIRED]`). |
| **Stage 4** | `pipeline.py` / `refine_with_answer()` | Combines original prompt + user follow-up answer into a final ready-to-use prompt. |

### CLAMBER Mapping Note

CLAMBER classifies queries into **2 states** (`Ambiguous` / `Unambiguous`) and **8 categories** (`UNFAMILIAR`, `CONTRADICTION`, `LEXICAL`, `SEMANTIC`, `WHO`, `WHEN`, `WHERE`, `WHAT`). Our CLI maps those into practical UX labels (`UNCLEAR`, `INCOMPLETE`, `COMPLETE`, plus `INVALID`) while preserving the underlying CLAMBER label and category.
