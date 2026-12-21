from evaluator.golden import golden_info, load_cases, select
from tests.conftest import REPO_EVAL


def test_the_golden_set_loads_and_describes_itself() -> None:
    cases = load_cases(REPO_EVAL / "golden.jsonl")
    assert len(cases) == 33
    info = golden_info(cases, 8, "gemini-test")
    names = [c["name"] for c in info["categories"]]
    assert names[0] == "fact" and "unanswerable" in names
    unanswerable = next(c for c in info["categories"] if c["name"] == "unanswerable")
    assert unanswerable == {"name": "unanswerable", "cases": 4, "answerable": 0}
    assert sum(c["cases"] for c in info["categories"]) == 33
    assert info["judge_calls_per_case"] == 8 and info["judge_model"] == "gemini-test"


def test_select_by_category() -> None:
    cases = load_cases(REPO_EVAL / "golden.jsonl")
    assert select(cases, None) == cases
    picked = select(cases, ["multi_hop", "false_premise"])
    assert {c.category for c in picked} == {"multi_hop", "false_premise"}
    assert len(picked) == 5
