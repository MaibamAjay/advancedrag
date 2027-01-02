# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Retrieval evaluation against a running stack: `python eval/run_eval.py`.

Signs in as an eval user, uploads eval/sample.pdf and eval/distractor.md (once),
asks every question in eval/questions.jsonl, and reports:
- hit rate at k: a question is a hit when one of the top-k retrieved chunks comes
  from the expected document and covers the expected page;
- average end-to-end latency of /api/chat (retrieval + answer generation).

Standard library only. Uses the chat API's debug mode to see the retrieved chunks.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))
from client import ApiError, Client  # noqa: E402

HERE = Path(__file__).parent


def is_hit(chunk: dict[str, Any], expected_document: str, expected_page: int | None) -> bool:
    if chunk["filename"] != expected_document:
        return False
    if expected_page is None:
        return True
    start, end = chunk["page_from"], chunk["page_to"]
    return start is not None and start <= expected_page <= (end or start)


def ask_timed(client: Client, question: str) -> tuple[dict[str, Any], float]:
    """The response and its latency in ms, without the time spent waiting for a usage limit."""
    while True:
        start = time.perf_counter()
        try:
            response = client.ask(question, debug=True)
        except ApiError as exc:
            if exc.status != 429 or int(exc.retry_after or 7200) > 3600:  # not today
                raise
            print(f"usage limit reached; waiting {exc.retry_after} s", file=sys.stderr)
            time.sleep(int(exc.retry_after))
        else:
            return response, (time.perf_counter() - start) * 1000


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://localhost:8080")
    parser.add_argument("--email", default="eval@example.org")
    parser.add_argument("--password", default="eval user password")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--questions", type=Path, default=HERE / "questions.jsonl")
    args = parser.parse_args()

    client = Client(args.base_url)
    client.sign_in(args.email, args.password)
    for name in ("sample.pdf", "distractor.md"):
        doc = client.ensure_uploaded(HERE / name)
        client.wait_ready(doc["id"])

    questions = [json.loads(line) for line in args.questions.read_text().splitlines() if line]
    hits, latencies, retrieval_ms = 0, [], []
    print(f"{'#':>2}  {'hit':4} {'rank':>4} {'latency':>9}  question / answer")
    for i, q in enumerate(questions, start=1):
        response, latency_ms = ask_timed(client, q["question"])
        latencies.append(latency_ms)
        retrieval_ms.append(response["timings"]["encode"] + response["timings"]["search"])

        top = (response.get("debug") or [])[: args.k]
        expected = (q["expected_document"], q.get("expected_page"))
        rank = next((n for n, c in enumerate(top, 1) if is_hit(c, *expected)), None)
        hits += rank is not None
        answer = " ".join(response["answer"].split())
        hit = "yes" if rank else "NO"
        print(f"{i:>2}  {hit:4} {rank or '-':>4} {latency_ms:>7.0f}ms  {q['question']}")
        print(f"{'':22}-> {answer[:110]}{'…' if len(answer) > 110 else ''}")
        print(f"{'':22}   expected: {expected[0]} p{expected[1]} | {q['notes']}")

    n = len(questions)
    print()
    print(f"hit rate @{args.k}:        {hits}/{n} = {hits / n:.0%}")
    avg, avg_retrieval = sum(latencies) / n, sum(retrieval_ms) / n
    print(f"average latency:      {avg:.0f} ms (retrieval only: {avg_retrieval:.0f} ms)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
