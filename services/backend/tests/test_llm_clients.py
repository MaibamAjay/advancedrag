"""LLM provider clients against a mock HTTP endpoint (no network)."""

import json

import httpx2
import pytest

from app.clients.llm import GEMINI_BASE_URL, ChatCompletionsLLM, LLMError, Usage, make_llm
from app.config import ApiSettings

BASE = {
    "database_url": "postgresql+psycopg://u:p@db:5432/rag",
    "redis_url": "redis://redis:6379/0",
    "llm_model": "gemini-3.5-flash-lite",
    "jwt_secret": "s" * 32,
}


def gemini(handler) -> tuple[ChatCompletionsLLM, list[httpx2.Request]]:
    seen: list[httpx2.Request] = []

    def record(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return handler(request)

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(record))
    llm = ChatCompletionsLLM("test-key", "gemini-3.5-flash-lite", GEMINI_BASE_URL, 10, client)
    return llm, seen


async def test_gemini_generate_sends_chat_completion_and_reads_answer() -> None:
    def handler(_: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "gemini-3.5-flash-lite",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Twenty five days [1]."},
                    }
                ],
            },
        )

    llm, seen = gemini(handler)
    assert await llm.generate("Use only sources.", "Sources: [1] ... Question: leave?") == (
        "Twenty five days [1]."
    )
    request = seen[0]
    assert str(request.url) == GEMINI_BASE_URL + "chat/completions"
    assert request.headers["authorization"] == "Bearer test-key"
    body = json.loads(request.content)
    assert body["model"] == "gemini-3.5-flash-lite"
    assert body["messages"] == [
        {"role": "system", "content": "Use only sources."},
        {"role": "user", "content": "Sources: [1] ... Question: leave?"},
    ]


async def test_gemini_stream_yields_deltas() -> None:
    def chunk(text: str | None) -> str:
        delta = {"content": text} if text is not None else {}
        payload = {
            "id": "x",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "m",
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        }
        return f"data: {json.dumps(payload)}\n\n"

    sse = chunk("Twenty ") + chunk("five days") + chunk(None) + chunk(" [1].") + "data: [DONE]\n\n"

    def handler(request: httpx2.Request) -> httpx2.Response:
        assert json.loads(request.content)["stream"] is True
        return httpx2.Response(
            200, content=sse.encode(), headers={"content-type": "text/event-stream"}
        )

    llm, _ = gemini(handler)
    parts = [delta async for delta in llm.stream("i", "p")]
    assert parts == ["Twenty ", "five days", " [1]."]


async def test_gemini_http_error_becomes_llm_error() -> None:
    llm, _ = gemini(lambda _: httpx2.Response(401, json={"error": {"message": "bad key"}}))
    with pytest.raises(LLMError):
        await llm.generate("i", "p")
    with pytest.raises(LLMError):
        [d async for d in llm.stream("i", "p")]


def test_provider_keys_are_required_per_provider() -> None:
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        ApiSettings(**BASE, llm_provider="gemini")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        ApiSettings(**BASE, llm_provider="openai", gemini_api_key="g")
    settings = ApiSettings(**BASE, llm_provider="gemini", gemini_api_key="g")
    assert settings.openai_api_key is None  # OpenAI key not needed for Gemini
    assert isinstance(make_llm(settings), ChatCompletionsLLM)


async def test_plain_text_ok_reply_is_an_llm_error() -> None:
    """A non-JSON 200 reply (e.g. a placeholder page) must fail cleanly, not crash or go blank."""
    client = httpx2.AsyncClient(
        transport=httpx2.MockTransport(
            lambda _: httpx2.Response(200, text="OK", headers={"content-type": "text/plain"})
        )
    )
    llm = ChatCompletionsLLM("t", "gemini-3.5-flash-lite", GEMINI_BASE_URL, 10, client)
    with pytest.raises(LLMError):
        await llm.generate("i", "p")
    with pytest.raises(LLMError):
        [d async for d in llm.stream("i", "p")]


async def test_gemini_reports_its_token_count() -> None:
    tokens = {"prompt_tokens": 90, "completion_tokens": 10, "total_tokens": 130}  # with thinking
    base = {"id": "x", "created": 0, "model": "m", "usage": tokens}
    message = {"role": "assistant", "content": "Yes."}
    reply = {
        **base,
        "object": "chat.completion",
        "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
    }
    event = {
        **base,
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": "Yes."}, "finish_reason": None}],
    }
    last = {**event, "choices": []}

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        if not body.get("stream"):
            return httpx2.Response(200, json=reply)
        assert body["stream_options"] == {"include_usage": True}
        sse = "".join(f"data: {json.dumps(e)}\n\n" for e in (event, last)) + "data: [DONE]\n\n"
        return httpx2.Response(
            200, content=sse.encode(), headers={"content-type": "text/event-stream"}
        )

    llm, _ = gemini(handler)
    whole, streamed = Usage(), Usage()
    assert await llm.generate("i", "p", whole) == "Yes."
    assert [d async for d in llm.stream("i", "p", streamed)] == ["Yes."]
    assert whole.total_tokens == streamed.total_tokens == 130


@pytest.mark.parametrize(("status", "retryable"), [(503, True), (429, False), (401, False)])
async def test_each_attempt_is_one_request(status: int, retryable: bool) -> None:
    """The SDK must not retry by itself: the usage limits would not see it."""
    llm, seen = gemini(lambda _: httpx2.Response(status, json={"error": {"message": "no"}}))
    with pytest.raises(LLMError) as error:
        await llm.generate("i", "p")
    assert error.value.retryable is retryable and len(seen) == 1
