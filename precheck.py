"""Stage 1: Fast, deterministic Python Pre-Check"""

from __future__ import annotations

import re

from models import PreCheckResult

# Short valid technical/domain acronyms that must NEVER be flagged as gibberish.
KNOWN_SHORT_TERMS = {
    "ai", "ml", "ui", "ux", "js", "ts", "py", "go", "c#", "c++",
    "sql", "css", "html", "http", "https", "api", "rest", "jwt", "npm", "cli",
    "mcp", "llm", "rag", "orm", "rls", "crud", "json", "yaml", "xml", "git",
    "ssh", "dns", "tcp", "udp", "cpu", "gpu", "ram", "aws", "gcp", "php",
    "oop", "mvc", "tdd", "ci", "cd", "seo", "kpi", "roi", "pdf", "csv",
    "regex", "docker", "linux", "react", "nextjs", "nestjs", "prisma", "python",
}

DEICTIC_PRONOUNS = {"this", "that", "it", "they", "them", "he", "she", "those", "these"}


def _is_gibberish_token(token: str) -> bool:
    """Detect keyboard mash like 'dklgdjglj' without flagging acronyms like SQL/CSS/npm."""
    clean = re.sub(r"[^a-zA-Z0-9+#]", "", token).lower()
    if not clean:
        return True
    if clean in KNOWN_SHORT_TERMS or clean.isdigit():
        return False

    letters = re.sub(r"[^a-z]", "", clean)
    if not letters:
        return True
    if len(letters) >= 4 and len(set(letters)) == 1:
        return True

    vowels = sum(1 for ch in letters if ch in "aeiouy")
    if len(letters) >= 6 and vowels == 0:
        return True
    if len(letters) >= 8 and (vowels / len(letters)) < 0.12:
        return True
    if re.search(r"[bcdfghjklmnpqrstvwxz]{6,}", letters):
        return True
    return False


def _detect_unresolved_pronoun(prompt: str, words: list[str]) -> str | None:
    """Detect short standalone prompts with unresolved pronouns (CLAMBER SEMANTIC).

    Conservative by design: avoids false positives on clear technical prompts
    like 'Explain how it works in Python asyncio' or 'Write a script that reads CSV'.
    """
    lower_words = [re.sub(r"[^a-z]", "", w.lower()) for w in words]
    lower_words = [w for w in lower_words if w]
    if not lower_words or len(lower_words) > 9:
        return None

    if any(w in KNOWN_SHORT_TERMS for w in lower_words):
        return None
    if re.search(r"\b(in|about|for|using|with)\s+[a-z]{3,}", prompt.lower()):
        if not re.search(
            r"\b(in|about|for|using|with)\s+(it|that|this|them|him|her)\b",
            prompt.lower(),
        ):
            return None

    for idx, word in enumerate(lower_words):
        if word in DEICTIC_PRONOUNS:
            if word == "that" and idx >= 2 and idx + 1 < len(lower_words):
                prev = lower_words[idx - 1]
                if prev not in {
                    "is", "was", "are", "were", "about", "fix", "explain", "do", "does", "did"
                }:
                    continue
            return word
    return None


def pre_check(prompt: str) -> PreCheckResult:
    """Run Stage 1 check for INVALID inputs and unresolved-pronoun hints."""
    stripped = prompt.strip()
    if not stripped:
        return PreCheckResult(is_invalid=True, invalid_reason="Prompt is empty.", word_count=0)

    if not re.search(r"[a-zA-Z0-9\u1780-\u17FF]", stripped):
        return PreCheckResult(
            is_invalid=True,
            invalid_reason="Prompt contains only punctuation or symbols.",
            word_count=0,
        )

    words = stripped.split()
    word_count = len(words)

    if len(stripped) < 2:
        return PreCheckResult(
            is_invalid=True,
            invalid_reason="Prompt is too short to express a request.",
            word_count=word_count,
        )

    if all(_is_gibberish_token(tok) for tok in words):
        return PreCheckResult(
            is_invalid=True,
            invalid_reason="Prompt looks like random characters or gibberish.",
            word_count=word_count,
        )

    pronoun = _detect_unresolved_pronoun(stripped, words)
    return PreCheckResult(
        is_invalid=False,
        unresolved_pronoun_hint=pronoun,
        word_count=word_count,
    )
