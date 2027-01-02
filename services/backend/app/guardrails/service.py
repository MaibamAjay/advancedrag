"""Runs the checks that need only the question. The topical check runs with retrieval."""

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass

from app.clients.llm import TextGenerator
from app.config import ApiSettings
from app.guardrails.base import Block
from app.guardrails.injection import (
    BLOCKED,
    InjectionScorer,
    judge_is_safe,
    load_injection_scorer,
)
from app.guardrails.pii import PiiGuard, PiiResult
from app.guardrails.secrets import SecretGuard
from app.guardrails.validation import NO_SUBJECT, PromptValidator

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Checked:
    text: str  # the question as external models may see it (PII masked)
    masked: tuple[str, ...] = ()
    block: Block | None = None
    values: tuple[tuple[str, str], ...] = ()  # what the masks hide, for the local search
    needs_history: bool = False  # names no subject: meaningless without the conversation


@dataclass(frozen=True)
class CheckedHistory:
    turns: tuple[tuple[str, str], ...]  # (question, answer) as external models may see them
    values: tuple[tuple[str, str], ...]


class Guardrails:
    def __init__(
        self,
        validator: PromptValidator,
        secrets: SecretGuard,
        pii: PiiGuard,
        injection: InjectionScorer | None,
        safe_max: float,
        block_min: float,
    ) -> None:
        self.validator = validator
        self.secrets = secrets
        self.pii = pii
        self.injection = injection
        self.safe_max = safe_max
        self.block_min = block_min

    def _check_local(
        self, question: str, has_history: bool
    ) -> tuple[Block | None, PiiResult, float]:
        """CPU-bound; cheapest first, stopping at the first block."""
        unchecked = PiiResult(question, ())
        block = self.validator.check(question)
        if block is NO_SUBJECT and has_history:
            block = None  # the chat decides, with the conversation
        if block := block or self.secrets.check(question):
            return block, unchecked, 0.0
        pii = self.pii.check(question)
        if pii.block:
            return pii.block, unchecked, 0.0
        return None, pii, self.injection.score(question) if self.injection else 0.0

    async def check(self, question: str, llm: TextGenerator, has_history: bool = False) -> Checked:
        """Raises LLMError when the second opinion is needed but the LLM is unavailable."""
        block, pii, score = await asyncio.to_thread(self._check_local, question, has_history)
        if block is None and score > self.block_min:
            block = BLOCKED
        elif block is None and score > self.safe_max:
            safe = await judge_is_safe(llm, pii.text)
            logger.info("suspicious question (score %.2f), judged safe=%s", score, safe)
            block = None if safe else BLOCKED
        # Never the question itself: only which check acted.
        if block:
            logger.info("question blocked by %s (injection score %.2f)", block.guard, score)
        elif pii.masked:
            logger.info("masked in question: %s", ", ".join(pii.masked))
        needs_history = has_history and self.validator.check(question) is NO_SUBJECT
        return Checked(pii.text, pii.masked, block, pii.values, needs_history)

    def check_history(self, turns: Sequence[tuple[str, str]]) -> CheckedHistory:
        """The browser sends the history, so it is checked like a question. CPU-bound.

        A turn that would be blocked is left out. Answers keep their names: the language model
        wrote them.
        """
        safe: list[tuple[str, str]] = []
        values: list[tuple[str, str]] = []
        for question, answer in turns:
            text = f"{question}\n{answer}"
            pii = self.pii.check(question)
            if self.secrets.check(text) or pii.block or self.pii.check(answer).block:
                continue
            if self.injection and self.injection.score(text) > self.safe_max:
                continue
            safe.append((pii.text, answer))
            values += pii.values
        return CheckedHistory(tuple(safe), tuple(values))


def load_guardrails(settings: ApiSettings) -> Guardrails:
    """Load every model (slow: call once per process, off the event loop)."""
    pii = PiiGuard(settings.pii_min_score)
    vocab = pii.nlp.vocab
    return Guardrails(
        PromptValidator(
            is_known_word=vocab.has_vector,
            stop_words=frozenset(pii.nlp.Defaults.stop_words),
            max_score=settings.gibberish_max_score,
        ),
        SecretGuard(),
        pii,
        load_injection_scorer(settings),
        settings.prompt_guard_safe_max,
        settings.prompt_guard_block_min,
    )
