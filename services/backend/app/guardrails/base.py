"""What a guardrail reports when it stops a question."""

from dataclasses import dataclass
from typing import Literal

GuardName = Literal["prompt_validation", "secrets", "pii", "prompt_injection", "topical"]


@dataclass(frozen=True)
class Block:
    guard: GuardName
    message: str  # shown to the user
