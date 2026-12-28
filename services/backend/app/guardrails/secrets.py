"""Passwords and access keys in the question, found with Betterleaks (runs locally).

Betterleaks can ask a provider whether a key works, and skips lines with a "betterleaks:allow"
comment. Both are made for scanning code and stay off here. The rules are in betterleaks.toml.
"""

import subprocess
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


class _Scanner(Protocol):
    def finds_secret(self, text: str) -> bool: ...


class _Library:
    """In process: about a millisecond per question. Safe to share between threads."""

    def __init__(self) -> None:
        self._scanner = create_scanner(config_path=str(CONFIG), allow_signatures=[], redact=True)

    def finds_secret(self, text: str) -> bool:
        return bool(self._scanner.scan_string(text))


class _CommandLine:
    """The same engine and rules as a program (dev dependency), about 0.4 s per question."""

    def finds_secret(self, text: str) -> bool:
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
            ],
            input=text.encode(),
            capture_output=True,
            timeout=CLI_TIMEOUT_SECONDS,
        )
        if result.returncode not in (0, 1):  # 1: found something. Never pass unchecked.
            raise RuntimeError(f"betterleaks failed with exit code {result.returncode}")
        return result.returncode == 1


class SecretGuard:
    def __init__(self) -> None:
        self._scanner: _Scanner = _CommandLine() if create_scanner is None else _Library()

    def check(self, text: str) -> Block | None:
        return BLOCKED if self._scanner.finds_secret(text) else None
