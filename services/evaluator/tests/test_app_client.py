import httpx
import pytest

from evaluator.app_client import AppClient, AppError


def make_client(*replies: httpx.Response) -> tuple[AppClient, list[float]]:
    queue, waits = list(replies), []
    transport = httpx.MockTransport(lambda _: queue.pop(0))
    return AppClient("http://app", transport=transport, sleep=waits.append), waits


def test_ask_waits_for_the_apps_usage_limit() -> None:
    limited = httpx.Response(429, json={"detail": "limit"}, headers={"Retry-After": "42"})
    client, waits = make_client(limited, httpx.Response(200, json={"answer": "Yes."}))
    assert client.ask("q?") == {"answer": "Yes."}
    assert waits == [42]


def test_other_errors_are_raised() -> None:
    client, waits = make_client(httpx.Response(502, json={"detail": "down"}))
    with pytest.raises(AppError) as error:
        client.ask("q?")
    assert error.value.status == 502 and waits == []


def test_the_daily_limit_is_not_waited_for() -> None:
    limited = httpx.Response(429, json={"detail": "limit"}, headers={"Retry-After": "40000"})
    client, waits = make_client(limited)
    with pytest.raises(AppError):
        client.ask("q?")
    assert waits == []
