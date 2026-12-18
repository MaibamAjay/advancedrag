# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""End-to-end check of a running stack: `python eval/e2e.py --base-url http://localhost:8080`.

Register a fresh user, upload eval/sample.pdf, wait until it is ready, ask one
question, and require an answer with at least one citation. CI runs it against a
stack started with the fake embedding and LLM providers. Exit code 0 = pass.
"""

import argparse
import sys
import time
import urllib.error
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from client import Client  # noqa: E402

HERE = Path(__file__).parent
QUESTION = "How many days of paid annual leave do full-time employees get?"


def wait_healthy(client: Client, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            if client.request("GET", "/health")["status"] == "ok":
                return
        except Exception:  # noqa: BLE001, S110 - 503 or not reachable yet: keep polling
            pass
        if time.monotonic() > deadline:
            raise TimeoutError(f"/api/health not ok after {timeout_s}s")
        time.sleep(3)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://localhost:8080")
    parser.add_argument("--timeout", type=float, default=900, help="seconds to wait for ingestion")
    args = parser.parse_args()

    client = Client(args.base_url)
    step = "wait for /api/health"
    try:
        wait_healthy(client, 300)
        step = "register and log in"
        client.sign_in(f"e2e-{uuid.uuid4().hex[:8]}@example.org", "e2e test password")
        step = "upload eval/sample.pdf"
        doc = client.upload(HERE / "sample.pdf")
        assert doc["status"] == "queued", doc
        step = "wait until ready"
        doc = client.wait_ready(doc["id"], args.timeout)
        print(f"ready: {doc['filename']}, {doc['page_count']} pages, {doc['chunk_count']} chunks")
        step = "ask a question"
        answer = client.ask(QUESTION)
        assert answer["answer"].strip(), "empty answer"
        assert not answer["no_answer"], f"no-answer reply: {answer['answer']}"
        assert answer["citations"], "answer has no citations"
        assert answer["reranked"] is False
    except (AssertionError, RuntimeError, TimeoutError, urllib.error.URLError) as exc:
        print(f"E2E FAILED at '{step}': {exc}", file=sys.stderr)
        return 1

    cites = ", ".join(
        f"[{c['number']}] {c['filename']} p{c['page_from']}" for c in answer["citations"]
    )
    print(f"answer: {answer['answer']}")
    print(f"citations: {cites}")
    print("E2E PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
