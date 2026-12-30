"""Sample questions per topic: grouping, the LLM reply, and indexing by the worker."""

import json
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from redis import Redis

import app.worker.tasks as tasks
import app.worker.topics as worker_topics
from app.clients.llm import LLMError, Usage
from app.clients.usage import UsageLimitError
from app.config import WorkerSettings
from app.guardrails.topical import topic_score
from app.rag.topics import (
    OVERVIEW_PARTS,
    PROFILE_INSTRUCTIONS,
    Topic,
    TopicError,
    build_topics,
    parse_profile,
    parse_reply,
    write_profile,
    write_questions,
)
from app.worker.ingest import Resources, ingest
from app.worker.topics import index_topics
from tests.test_ingest import MARKDOWN, add_document, resources, row  # noqa: F401 - fixture

H1, H2 = ("Guide", "Refunds"), ("Guide", "Prices")


def test_one_topic_per_section_long_sections_split() -> None:
    chunks = [(H1, "a" * 60), (H1, "b" * 60), (H1, "c" * 30), (H2, "d")]
    topics = build_topics(chunks, max_chars=100, max_topics=10)
    assert [(t.title, t.text[0]) for t in topics] == [
        ("Guide > Refunds", "a"),
        ("Guide > Refunds", "b"),
        ("Guide > Prices", "d"),
    ]
    assert "c" in topics[1].text


def test_very_long_documents_share_topics() -> None:
    chunks = [((f"S{i}",), "x" * 100) for i in range(25)]
    topics = build_topics(chunks, max_chars=90, max_topics=10)
    assert len(topics) == 9
    assert topics[0].title == "S0 / S1 / S2" and len(topics[0].text) <= 100


def reply(*numbers: int) -> str:
    return json.dumps([{"topic": n, "questions": [f"q{n}a", f"q{n}b"]} for n in numbers])


def test_reply_parsing() -> None:
    assert parse_reply(f"```json\n{reply(2, 1)}\n```", 2) == [["q1a", "q1b"], ["q2a", "q2b"]]
    for bad in ("sorry", reply(1), '[{"topic": 1, "questions": ["only one"]}]'):
        with pytest.raises(TopicError):
            parse_reply(bad, 2)


async def test_topics_share_calls() -> None:
    class LLM:
        prompts: list[str] = []

        async def generate(self, _instructions: str, prompt: str) -> str:
            self.prompts.append(prompt)
            return reply(*range(1, prompt.count("### Topic") + 1))

    llm = LLM()
    questions = await write_questions(llm, [Topic("t", "x")] * 5, 2)  # type: ignore[arg-type]
    assert len(questions) == 5 and len(llm.prompts) == 3


PROFILE = {
    "overview": {
        "summary": "S",
        "key_points": ["a", "b"],
        "conclusions": "C",
        "purpose": "P",
        "authorship": " ",
    },
    "unrelated": [f"u{i}" for i in range(25)],
}


def test_profile_parsing() -> None:
    profile = parse_profile(f"```json\n{json.dumps(PROFILE)}\n```")
    assert profile.overview["Key points"] == "- a\n- b"
    assert list(profile.overview) == list(OVERVIEW_PARTS[:-1])  # an empty part is left out
    assert len(profile.unrelated) == 20
    for bad in ("sorry", "{}", json.dumps({**PROFILE, "unrelated": ["one"]})):
        with pytest.raises(TopicError):
            parse_profile(bad)


async def test_profile_of_a_long_document_covers_every_section() -> None:
    class LLM:
        prompt = ""

        async def generate(self, _instructions: str, prompt: str) -> str:
            self.prompt = prompt
            return json.dumps(PROFILE)

    llm = LLM()
    topics = [Topic(f"T{i}", "x" * 1000) for i in range(20)]
    await write_profile(llm, topics, 10_000)  # type: ignore[arg-type]
    assert "T19" in llm.prompt and len(llm.prompt) < 11_000


@pytest.mark.parametrize(
    ("topic", "general", "unrelated", "contrast", "expected", "is_general"),
    [
        (0.80, 0.40, 0.40, 0.40, "direct", False),
        (0.51, 0.40, 0.40, 0.40, "rewrite", False),  # close to the minimum similarity
        (0.40, 0.40, 0.30, 0.30, "block", False),  # like nothing stored
        (0.70, 0.40, 0.90, 0.40, "block", False),  # closer to an unrelated question
        (0.45, 0.95, 0.40, 0.60, "direct", True),
        (0.45, 0.76, 0.40, 0.90, "block", True),  # the same request about another subject
    ],
)
def test_topic_score(
    topic: float,
    general: float,
    unrelated: float,
    contrast: float,
    expected: str,
    is_general: bool,
) -> None:
    score, found_general = topic_score(topic, general, unrelated, contrast, 0.5)
    band = "block" if score < 0.45 else "rewrite" if score <= 0.6 else "direct"
    assert (band, found_general) == (expected, is_general)


def stored(r: Resources, document_id: uuid.UUID) -> list[dict]:
    hits = r.search.search(
        index=r.settings.topics_index,
        body={"size": 100, "query": {"term": {"document_id": str(document_id)}}},
    )["hits"]["hits"]
    return [h["_source"] for h in hits]


def test_examples_and_overview_are_indexed_once(resources: Resources) -> None:  # noqa: F811
    doc_id = add_document(resources, "handbook.md", MARKDOWN.encode())
    ingest(doc_id, resources)
    assert row(resources, doc_id).topic_status == "pending"

    topics = index_topics(doc_id, resources)
    index_topics(doc_id, resources)  # a retried job replaces
    rows = stored(resources, doc_id)
    kinds = [r["kind"] for r in rows]
    assert topics > 1 and kinds.count("question") == 2 * topics
    assert kinds.count("overview") == len(OVERVIEW_PARTS) and kinds.count("unrelated") == 2
    doc = row(resources, doc_id)
    assert doc.topic_status == "ready"
    assert {r["owner_id"] for r in rows} == {str(doc.owner_id)}


@pytest.mark.parametrize("provider", ["openai", "gemini"])
def test_without_a_gemini_key_only_the_topics_fail(
    resources: Resources,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
) -> None:
    resources.settings = resources.settings.model_copy(
        update={"llm_provider": provider, "gemini_api_key": None}
    )
    monkeypatch.setattr(tasks, "get_resources", lambda: resources)
    doc_id = add_document(resources, "handbook.md", MARKDOWN.encode())
    ingest(doc_id, resources)
    tasks.generate_topics.run(str(doc_id))
    doc = row(resources, doc_id)
    assert (doc.status, doc.topic_status) == ("ready", "failed")


def test_worker_calls_count_for_the_application_and_the_owner(
    clean_redis: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Gemini:
        client = SimpleNamespace(close=AsyncMock())

        async def generate(self, instructions: str, prompt: str, usage: Usage) -> str:
            usage.total_tokens = 500
            if instructions == PROFILE_INSTRUCTIONS:
                return json.dumps(PROFILE)
            return reply(*range(1, prompt.count("### Topic") + 1))

    monkeypatch.setattr(worker_topics, "make_gemini", lambda *_: Gemini())
    settings = WorkerSettings(  # type: ignore[call-arg]
        llm_provider="gemini", gemini_api_key="k", topic_batch_size=2
    )
    owner = uuid.uuid4()
    _, questions = worker_topics._write(settings, [Topic("t", "x")] * 5, owner)
    assert len(questions) == 5
    redis = Redis.from_url(settings.redis_url)
    assert redis.zcard("llm:calls:app") == 4  # the overview and three batches
    calls = redis.zrange(f"llm:calls:user:{owner}", 0, -1)
    assert [c.rsplit(b":", 1)[1] for c in calls] == [b"500"] * 4
    redis.close()


def test_daily_limit_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    def refused(*_args: object) -> None:
        raise UsageLimitError("No more today.", 40_000)

    statuses: list[str] = []
    monkeypatch.setattr(tasks, "get_resources", lambda: None)
    monkeypatch.setattr(tasks, "index_topics", refused)
    monkeypatch.setattr(tasks, "set_topic_status", lambda _r, _d, s: statuses.append(s))
    tasks.generate_topics.run(str(uuid.uuid4()))
    assert statuses == ["failed"]


def test_llm_failure_is_retried_then_gives_up(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_args: object) -> None:
        raise LLMError("quota")

    statuses: list[str] = []
    monkeypatch.setattr(tasks, "get_resources", lambda: None)
    monkeypatch.setattr(tasks, "index_topics", broken)
    monkeypatch.setattr(tasks, "set_topic_status", lambda _r, _d, s: statuses.append(s))
    doc_id = str(uuid.uuid4())
    with pytest.raises(LLMError):
        tasks.generate_topics.run(doc_id)
    assert statuses == []
    tasks.generate_topics.push_request(retries=tasks.MAX_RETRIES)
    try:
        tasks.generate_topics.run(doc_id)
    finally:
        tasks.generate_topics.pop_request()
    assert statuses == ["failed"]
