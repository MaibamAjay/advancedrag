"""Passwords and access keys in the question, found with Yelp's detect-secrets (runs locally).

The detectors are called directly rather than through the library's `scan_line`, which is made
for code in a repository: a "pragma: allowlist secret" comment switches it off, it can call the
provider (AWS, Slack...) to verify a key, and it changes global state that threads would share.
"""

import re
from collections.abc import Iterator

from detect_secrets.core.plugins.util import get_mapping_from_secret_type_to_class
from detect_secrets.plugins.base import RegexBasedDetector
from detect_secrets.plugins.basic_auth import BasicAuthDetector
from detect_secrets.plugins.high_entropy_strings import (
    Base64HighEntropyString,
    HexHighEntropyString,
)
from detect_secrets.plugins.ip_public import IPPublicDetector
from detect_secrets.plugins.keyword import CONFIG_DENYLIST_REGEX_TO_GROUP, KeywordDetector
from detect_secrets.plugins.private_key import PrivateKeyDetector

from app.guardrails.base import Block

BLOCKED = Block(
    "secrets",
    "Your question contains what looks like a password or an access key. "
    "Please remove it and ask again.",
)

MIN_RANDOM = 20  # characters; shorter strings are not judged by how random they look
MIN_HEX = 32  # leaves short commit hashes and the parts of a UUID alone
MIN_PASSWORD = 6
PIECE = 200
_RUN = re.compile(r"[\w+/=-]+", re.ASCII)
_DIGIT = re.compile(r"\d")


class _NewerKeys(RegexBasedDetector):
    """Formats detect-secrets 1.5 does not know."""

    secret_type = "API key"  # noqa: S105
    denylist = (
        re.compile(r"\bAIza[\w-]{35}"),  # Google (Gemini)
        re.compile(r"\bhf_[A-Za-z0-9]{30,}"),  # Hugging Face
        re.compile(r"\bsk-[\w-]{20,}"),  # OpenAI, Anthropic
    )


class SecretGuard:
    def __init__(self) -> None:
        special = (
            Base64HighEntropyString,
            HexHighEntropyString,
            KeywordDetector,
            BasicAuthDetector,
            PrivateKeyDetector,
            IPPublicDetector,  # an address is not a secret
        )
        self.formats = [
            _NewerKeys(),
            *(c() for c in get_mapping_from_secret_type_to_class().values() if c not in special),
        ]
        self.certain = [BasicAuthDetector(), PrivateKeyDetector()]
        self.keyword = KeywordDetector()
        self.base64 = Base64HighEntropyString()
        self.hex = HexHighEntropyString()

    def _candidates(self, line: str) -> Iterator[str]:
        """Matches that count only if they contain a digit, which plain words do not."""
        for detector in self.formats:
            yield from detector.analyze_string(line)
        # The value runs to the end of the line: "password: what are the rules?"
        # In overlapping pieces: on one long repetitive line these patterns take over a second.
        for start in range(0, max(len(line) - PIECE // 2, 1), PIECE // 2):
            piece = line[start : start + PIECE]
            for value in self.keyword.analyze_string(piece, CONFIG_DENYLIST_REGEX_TO_GROUP):
                first = value.split()[0].strip("?.,;:!)")
                if len(first) >= MIN_PASSWORD:
                    yield first
        for word in line.split():
            # A long path is varied without being random; a key can contain slashes.
            for part in word.split("/") if "://" in word else [word]:
                for run in _RUN.findall(part):
                    if self._random(run):
                        yield run

    def _random(self, run: str) -> bool:
        if (
            len(run) >= MIN_HEX
            and all(c in self.hex.charset for c in run)
            and self.hex.calculate_shannon_entropy(run) > self.hex.entropy_limit
        ):
            return True
        return (
            len(run) >= MIN_RANDOM
            and self.base64.calculate_shannon_entropy(run) > self.base64.entropy_limit
        )

    def check(self, text: str) -> Block | None:
        for line in text.splitlines():
            if any(True for d in self.certain for _ in d.analyze_string(line)):
                return BLOCKED
            if any(_DIGIT.search(found) for found in self._candidates(line)):
                return BLOCKED
        return None
