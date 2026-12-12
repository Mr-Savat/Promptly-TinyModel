"""Stateless HTTP client for Atomic Chat's OpenAI-compatible Local API.

Uses only the Python standard library (urllib.request) so it runs with zero
external pip dependencies. Supports automatic model discovery via /v1/models,
optional llama.cpp `response_format: {"type": "json_object"}` probing with
automatic fallback, `<think>` tag stripping, and truncated JSON recovery.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

DEFAULT_BASE_URL = "http://127.0.0.1:1337/v1"
DEFAULT_MODEL = "Qwen/qwen2_5-3b-instruct-q4_k_m"
DEFAULT_TIMEOUT_SECONDS = 60
DEFAULT_MAX_TOKENS = 450


class LocalLlmError(RuntimeError):
    """Raised when the local Atomic Chat server is unreachable or errors."""


@dataclass
class LlmResponse:
    content: str
    model: str
    latency_ms: int
    used_json_mode: bool


class LocalLlmClient:
    """Stateless client for Atomic Chat (or any OpenAI-compatible local server)."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        model: str | None = None,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._explicit_model = model
        self._cached_model: str | None = None
        self.timeout_seconds = timeout_seconds
        self.max_tokens = max_tokens
        self._supports_json_mode: bool | None = None

    def list_models(self) -> list[str]:
        """Return currently loaded model IDs from /v1/models."""
        url = f"{self.base_url}/models"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise LocalLlmError(
                f"Cannot connect to Atomic Chat Local Server at {self.base_url}. "
                f"Make sure Atomic Chat is open and a model is loaded. ({exc.reason})"
            ) from exc
        except Exception as exc:
            raise LocalLlmError(f"Failed to query {url}: {exc}") from exc

        data = payload.get("data", [])
        if not isinstance(data, list):
            return []
        return [
            str(item["id"])
            for item in data
            if isinstance(item, dict) and isinstance(item.get("id"), str)
        ]

    def detect_loaded_model(self) -> str:
        """Resolve the active model ID, preferring explicit config, then /v1/models."""
        if self._explicit_model:
            return self._explicit_model
        if self._cached_model:
            return self._cached_model

        models = self.list_models()
        if not models:
            raise LocalLlmError(
                f"Atomic Chat server is running at {self.base_url}, but no model is loaded. "
                f"Open Atomic Chat and load '{DEFAULT_MODEL}' first."
            )
        self._cached_model = models[0]
        return self._cached_model

    def _post_chat(self, body: dict[str, Any]) -> tuple[dict[str, Any], int]:
        url = f"{self.base_url}/chat/completions"
        encoded = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=encoded,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer local-atomic-chat",
            },
            method="POST",
        )
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            raise LocalLlmError(f"HTTP {exc.code} from {url}: {err_body}") from exc
        except urllib.error.URLError as exc:
            raise LocalLlmError(
                f"Cannot connect to Atomic Chat at {self.base_url}: {exc.reason}"
            ) from exc
        except TimeoutError as exc:
            raise LocalLlmError(
                f"Request to {url} timed out after {self.timeout_seconds}s."
            ) from exc

        latency_ms = int(round((time.perf_counter() - start) * 1000))
        try:
            return json.loads(raw_bytes.decode("utf-8")), latency_ms
        except json.JSONDecodeError as exc:
            raise LocalLlmError(f"Invalid HTTP JSON response from {url}: {exc}") from exc

    def chat_completion(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.1,
        max_tokens: int | None = None,
        expect_json: bool = True,
    ) -> LlmResponse:
        """Send a fresh stateless chat completion request to the local tiny model."""
        model = self.detect_loaded_model()
        base_body: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens or self.max_tokens,
        }

        used_json_mode = False
        payload: dict[str, Any]
        latency_ms: int

        if expect_json and self._supports_json_mode is not False:
            try_body = {**base_body, "response_format": {"type": "json_object"}}
            try:
                payload, latency_ms = self._post_chat(try_body)
                self._supports_json_mode = True
                used_json_mode = True
            except LocalLlmError as exc:
                # Only fall back if server rejected response_format (HTTP 400/422)
                if "HTTP 400" in str(exc) or "HTTP 422" in str(exc):
                    self._supports_json_mode = False
                    payload, latency_ms = self._post_chat(base_body)
                else:
                    raise
        else:
            payload, latency_ms = self._post_chat(base_body)

        choices = payload.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise LocalLlmError("Local LLM returned no choices.")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise LocalLlmError("Local LLM returned empty message content.")

        return LlmResponse(
            content=clean_model_text(content),
            model=model,
            latency_ms=latency_ms,
            used_json_mode=used_json_mode,
        )


def clean_model_text(text: str) -> str:
    """Strip <think>...</think> blocks and surrounding markdown code fences."""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()
    fence_match = re.match(
        r"^```(?:json|text|markdown|md)?\s*\n?([\s\S]*?)\n?```$",
        cleaned,
        flags=re.IGNORECASE,
    )
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return cleaned


def parse_json_safely(raw_text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse JSON from tiny-model text, attempting safe recovery if truncated."""
    cleaned = clean_model_text(raw_text)
    if not cleaned:
        return None, "empty_output"

    # 1. Direct parse
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed, None
    except json.JSONDecodeError:
        pass

    # 2. Extract outermost { ... } block
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidate = cleaned[start : end + 1]
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed, "extracted_json_substring"
        except json.JSONDecodeError:
            pass

    # 3. Best-effort recovery for truncated JSON (hit max_tokens mid-response)
    if start != -1:
        snippet = cleaned[start:]
        # Close an unclosed string if needed, then close open brackets/braces
        in_string = False
        escaped = False
        stack: list[str] = []
        for ch in snippet:
            if escaped:
                escaped = False
                continue
            if ch == "\\" and in_string:
                escaped = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if not in_string:
                if ch == "{":
                    stack.append("}")
                elif ch == "[":
                    stack.append("]")
                elif ch in ("}", "]") and stack and stack[-1] == ch:
                    stack.pop()

        repaired = snippet.rstrip(", \t\r\n")
        if in_string:
            repaired += '"'
        repaired += "".join(reversed(stack))
        # Remove trailing commas right before closing delimiters
        repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
        try:
            parsed = json.loads(repaired)
            if isinstance(parsed, dict):
                return parsed, "recovered_truncated_json"
        except json.JSONDecodeError:
            pass

    return None, "unparseable_json"
