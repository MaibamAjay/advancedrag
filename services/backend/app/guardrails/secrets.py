"""Passwords and access keys in questions and documents, found with Betterleaks (runs locally).

Betterleaks can ask a provider whether a key works, and skips lines with a "betterleaks:allow"
comment. Both are made for scanning code and stay off here. The rules are in betterleaks.toml.
"""

import json
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from app.guardrails.base import Block

try:
    from betterleaks_sdk import create_scanner
except ImportError:  # Windows, where only the tests run: there is no in-process library
    create_scanner = None

BLOCKED = Block(
    "secrets",
    "Your question contains what looks like a password or an access key. "
    "Please remove it and ask again.",
)

CONFIG = Path(__file__).with_name("betterleaks.toml")
CLI_TIMEOUT_SECONDS = 30
MAX_INPUT_BYTES = 64 * 1024 * 1024  # the library's upper limit; it raises above it
# A secret this long, with a digit, is also removed where it stands alone ("use hunter22").
MIN_REPEATED_CHARS = 8


@dataclass(frozen=True)
class SecretMatch:
    """Never log it: `repr` hides both values."""

    full: str = field(repr=False)  # with its surroundings: "password: hunter22"
    value: str = field(repr=False)  # "hunter22"


class _Scanner(Protocol):
    def finds_secret(self, text: str) -> bool: ...

    def matches(self, text: str) -> list[SecretMatch]: ...


class _Library:
    """In process: about a millisecond per question. Safe to share between threads."""

    def __init__(self) -> None:
        self._scanner = create_scanner(
            config_path=str(CONFIG), allow_signatures=[], max_input_bytes=MAX_INPUT_BYTES
        )

    def finds_secret(self, text: str) -> bool:
        return bool(self._scanner.scan_string(text))

    def matches(self, text: str) -> list[SecretMatch]:
        found = self._scanner.scan_string(text)
        return [SecretMatch(f.match.full, f.match.value) for f in found]


class _CommandLine:
    """The same engine and rules as a program (dev dependency), about 0.4 s per question."""

    def _run(self, text: str, *options: str) -> subprocess.CompletedProcess[bytes]:
        result = subprocess.run(  # noqa: S603
            [  # noqa: S607
                "betterleaks",
                "stdin",
                f"--config={CONFIG}",
                "--no-allow-signatures",
                "--max-decode-depth=0",  # the library's default
                "--validate=false",
                "--analyze=false",
                "--silent",
                *options,
            ],
            input=text.encode(),
            capture_output=True,
            timeout=CLI_TIMEOUT_SECONDS,
        )
        if result.returncode not in (0, 1):  # 1: found something. Never pass unchecked.
            raise RuntimeError(f"betterleaks failed with exit code {result.returncode}")
        return result

    def finds_secret(self, text: str) -> bool:
        return self._run(text).returncode == 1

    def matches(self, text: str) -> list[SecretMatch]:
        lines = self._run(text, "--output=-", "--jsonl").stdout.decode().splitlines()
        records = [json.loads(line) for line in lines]
        if not any(r.get("scan", {}).get("state") == "complete" for r in records):
            raise RuntimeError("betterleaks did not finish its scan")
        found = [r["finding"]["match"] for r in records if "finding" in r]
        return [SecretMatch(m["full"], m["value"]) for m in found]


def _occurrences(text: str, part: str) -> Iterator[int]:
    start = text.find(part)
    while start >= 0:
        yield start
        start = text.find(part, start + len(part))


class SecretGuard:
    def __init__(self) -> None:
        self._scanner: _Scanner = _CommandLine() if create_scanner is None else _Library()

    def check(self, text: str) -> Block | None:
        return BLOCKED if self._scanner.finds_secret(text) else None

    def find(self, text: str) -> list[tuple[int, int]]:
        """Where the secrets are (start, end), without the name in front of them. May overlap."""
        spans: list[tuple[int, int]] = []
        for match in set(self._scanner.matches(text)):
            offset = match.full.rfind(match.value) if match.value else -1
            if offset < 0 or match.full not in text:
                raise RuntimeError("betterleaks reported a secret that is not in the text")
            for start in _occurrences(text, match.full):
                spans.append((start + offset, start + offset + len(match.value)))
            if len(match.value) >= MIN_REPEATED_CHARS and any(c.isdigit() for c in match.value):
                for start in _occurrences(text, match.value):
                    end = start + len(match.value)
                    if not (text[start - 1 : start].isalnum() or text[end : end + 1].isalnum()):
                        spans.append((start, end))
        return spans
