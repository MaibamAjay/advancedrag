"""LLM provider interface. The pipeline only sees `LLMClient`; providers are swappable.

- `openai`: OpenAI Responses API, model from LLM_MODEL.
- `gemini`: Google Gemini through its OpenAI-compatible Chat Completions endpoint.
- `fake`: deterministic, for tests and the end-to-end CI run (no network).

The SDK's own retries are off: each would be a call that the usage limits do not see. `MeteredLLM`
(app/clients/usage.py) retries and counts.
"""

import logging
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Protocol

import httpx2
from openai import APIConnectionError, AsyncOpenAI, InternalServerError, OpenAIError
from pydantic import SecretStr

from app.config import ApiSettings

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """The model could not produce an answer (network, quota, refusal, ...)."""

    def __init__(self, message: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable  # may work if asked again at once


def _failed(exc: OpenAIError) -> LLMError:
    retryable = isinstance(exc, APIConnectionError | InternalServerError)
    return LLMError(type(exc).__name__, retryable)


@dataclass
class Usage:
    """Filled in by the client during a call: prompt + reply tokens, if the provider says."""

    total_tokens: int | None = None

    def read(self, reported: Any) -> None:
        total = getattr(reported, "total_tokens", None)
        if isinstance(total, int):
            self.total_tokens = total


class TextGenerator(Protocol):
    """What the guardrails and the rewriter need: one prompt, one whole reply."""

    async def generate(self, instructions: str, prompt: str) -> str: ...


class LLMClient(Protocol):
    async def generate(self, instructions: str, prompt: str, usage: Usage | None = None) -> str: ...

    def stream(
        self, instructions: str, prompt: str, usage: Usage | None = None
    ) -> AsyncIterator[str]:
        """Yield the answer as text deltas."""
        ...


class OpenAILLM:
    def __init__(self, api_key: str, model: str, timeout_s: float) -> None:
        self.client = AsyncOpenAI(api_key=api_key, timeout=timeout_s, max_retries=0)
        self.model = model

    async def generate(self, instructions: str, prompt: str, usage: Usage | None = None) -> str:
        try:
            response = await self.client.responses.create(
                model=self.model, instructions=instructions, input=prompt
            )
        except OpenAIError as exc:
            raise _failed(exc) from exc
        if usage:
            usage.read(response.usage)
        return response.output_text

    async def stream(
        self, instructions: str, prompt: str, usage: Usage | None = None
    ) -> AsyncIterator[str]:
        try:
            events = await self.client.responses.create(
                model=self.model, instructions=instructions, input=prompt, stream=True
            )
            async for event in events:
                if event.type == "response.output_text.delta":
                    yield event.delta
                elif event.type == "response.completed" and usage:
                    usage.read(event.response.usage)
                elif event.type in ("response.failed", "error"):
                    raise LLMError(f"stream event {event.type}")
        except OpenAIError as exc:
            raise _failed(exc) from exc


GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


class ChatCompletionsLLM:
    """Any OpenAI-compatible Chat Completions endpoint (used for Gemini).

    These endpoints support Chat Completions (with streaming) but not the Responses
    API. No model-specific parameters are sent, so each model's defaults apply.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str,
        timeout_s: float,
        http_client: httpx2.AsyncClient | None = None,
    ) -> None:
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_s,
            max_retries=0,
            http_client=http_client,
        )
        self.model = model

    @staticmethod
    def _messages(instructions: str, prompt: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": instructions},
            {"role": "user", "content": prompt},
        ]

    async def generate(self, instructions: str, prompt: str, usage: Usage | None = None) -> str:
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=self._messages(instructions, prompt),  # type: ignore[arg-type]
            )
        except OpenAIError as exc:
            raise _failed(exc) from exc
        # A non-JSON reply (e.g. plain text "OK") comes back from the SDK as a bare string.
        choices = getattr(response, "choices", None)
        if not choices:
            raise LLMError("unexpected response from the model endpoint")
        if usage:
            usage.read(getattr(response, "usage", None))
        return choices[0].message.content or ""

    async def stream(
        self, instructions: str, prompt: str, usage: Usage | None = None
    ) -> AsyncIterator[str]:
        try:
            chunks = await self.client.chat.completions.create(
                model=self.model,
                messages=self._messages(instructions, prompt),  # type: ignore[arg-type]
                stream=True,
                stream_options={"include_usage": True},
            )
            if not hasattr(chunks, "__aiter__"):  # not a stream: e.g. plain text "OK"
                raise LLMError("unexpected response from the model endpoint")
            produced = False
            async for chunk in chunks:
                if usage:  # the last count is the total
                    usage.read(getattr(chunk, "usage", None))
                choices = getattr(chunk, "choices", None)
                if choices and choices[0].delta.content:
                    produced = True
                    yield choices[0].delta.content
            if not produced:  # a non-stream reply parses as an empty event stream
                raise LLMError("the model endpoint returned no answer")
        except OpenAIError as exc:
            raise _failed(exc) from exc


_SOURCE_HEADER = re.compile(r"^\[(\d+)\] ", re.MULTILINE)


class FakeLLM:
    """Echoes the numbers of the sources it was given, as citations."""

    def __init__(self) -> None:
        self.calls = 0

    def _answer(self, prompt: str) -> str:
        numbers = _SOURCE_HEADER.findall(prompt)
        cites = " ".join(f"[{n}]" for n in numbers)
        return f"Fake answer based on the sources {cites}.".replace(" .", ".")

    async def generate(self, instructions: str, prompt: str, usage: Usage | None = None) -> str:
        self.calls += 1
        return self._answer(prompt)

    async def stream(
        self, instructions: str, prompt: str, usage: Usage | None = None
    ) -> AsyncIterator[str]:
        self.calls += 1
        for word in self._answer(prompt).split(" "):
            yield word + " "


def make_gemini(api_key: SecretStr, model: str, timeout_s: float) -> ChatCompletionsLLM:
    return ChatCompletionsLLM(api_key.get_secret_value(), model, GEMINI_BASE_URL, timeout_s)


def make_llm(settings: ApiSettings) -> LLMClient:
    if settings.llm_provider == "fake":
        return FakeLLM()
    if settings.llm_provider == "gemini":
        assert settings.gemini_api_key is not None  # enforced by ApiSettings
        return make_gemini(settings.gemini_api_key, settings.llm_model, settings.llm_timeout_s)
    assert settings.openai_api_key is not None  # enforced by ApiSettings
    return OpenAILLM(
        settings.openai_api_key.get_secret_value(), settings.llm_model, settings.llm_timeout_s
    )
