"""Evaluate the LangGraph retrieval flow against a labeled question set."""

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from config import BASE_DIR, Settings, get_settings
from rag import NOT_FOUND_MESSAGE, build_llm, create_default_chain, load_prompt

DEFAULT_EVAL_FILE = BASE_DIR / "eval_questions.json"

JudgeFn = Callable[[str, str, str], bool]


def build_judge_fn(settings: Settings) -> JudgeFn:
    """Create a Gemini-based semantic answer judge from the versioned judge prompt."""
    llm = build_llm(settings)
    judge_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", load_prompt("eval_judge", settings.prompt_version, settings.prompts_dir)),
            (
                "human",
                "Question:\n{question}\n\nExpected Answer:\n{expected_answer}\n\n"
                "Actual Answer:\n{actual_answer}",
            ),
        ]
    )
    judge_chain = judge_prompt | llm | StrOutputParser()

    def judge(question: str, expected_answer: str, actual_answer: str) -> bool:
        verdict = (
            judge_chain.invoke(
                {
                    "question": question,
                    "expected_answer": expected_answer,
                    "actual_answer": actual_answer,
                }
            )
            .strip()
            .lower()
        )
        return "incorrect" not in verdict and "correct" in verdict

    return judge


def citation_matches(
    sources: list[dict[str, Any]],
    expected_file: str | None,
    expected_page: int | list[int] | None,
) -> bool:
    """Check whether the expected file name and page number appear in retrieved sources."""
    if not expected_file or expected_page is None:
        return False

    valid_pages = (
        {int(p) for p in expected_page}
        if isinstance(expected_page, list)
        else {int(expected_page)}
    )
    target_file = expected_file.strip().lower()

    for src in sources:
        src_file = str(src.get("file_name", "")).strip().lower()
        try:
            src_page = int(src.get("page"))
        except (TypeError, ValueError):
            continue
        if src_file == target_file and src_page in valid_pages:
            return True
    return False


def is_declined(result: dict[str, Any]) -> bool:
    """Return True when the assistant declined / reported missing information."""
    answer = str(result.get("answer", "")).strip().lower()
    return NOT_FOUND_MESSAGE.lower() in answer


def evaluate_dataset(
    dataset: list[dict[str, Any]],
    chain: Any,
    judge_fn: JudgeFn,
) -> dict[str, Any]:
    """Run every question in dataset through the chain and compute accuracy + failures."""
    total = len(dataset)
    passed = 0
    answerable_total = 0
    answerable_passed = 0
    citation_passed = 0
    semantic_passed = 0
    unanswerable_total = 0
    unanswerable_passed = 0
    failures: list[dict[str, Any]] = []

    for idx, item in enumerate(dataset, start=1):
        item_id = item.get("id", idx)
        question = str(item["question"])
        answerable = bool(item.get("answerable", True))
        expected_answer = str(item.get("expected_answer") or "")
        expected_file = item.get("expected_file")
        expected_page = item.get("expected_page")

        result = chain.invoke(question)
        actual_answer = str(result.get("answer", ""))
        actual_sources = list(result.get("sources", []))
        declined = is_declined(result)

        reasons: list[str] = []
        if not answerable:
            unanswerable_total += 1
            if not declined:
                reasons.append("failed_to_decline_unanswerable")
            if actual_sources:
                reasons.append("unexpected_sources_for_unanswerable")

            if not reasons:
                passed += 1
                unanswerable_passed += 1
        else:
            answerable_total += 1
            has_citation = citation_matches(actual_sources, expected_file, expected_page)
            if has_citation:
                citation_passed += 1
            else:
                reasons.append("missing_or_wrong_citation")

            if declined:
                reasons.append("false_decline")
            else:
                if judge_fn(question, expected_answer, actual_answer):
                    semantic_passed += 1
                else:
                    reasons.append("incorrect_answer")

            if not reasons:
                passed += 1
                answerable_passed += 1

        if reasons:
            failures.append(
                {
                    "id": item_id,
                    "question": question,
                    "answerable": answerable,
                    "expected_answer": expected_answer if answerable else NOT_FOUND_MESSAGE,
                    "expected_file": expected_file,
                    "expected_page": expected_page,
                    "actual_answer": actual_answer,
                    "actual_sources": actual_sources,
                    "reasons": reasons,
                }
            )

    accuracy = (passed / total * 100.0) if total else 0.0
    return {
        "total": total,
        "passed": passed,
        "accuracy": accuracy,
        "answerable_total": answerable_total,
        "answerable_passed": answerable_passed,
        "citation_passed": citation_passed,
        "semantic_passed": semantic_passed,
        "unanswerable_total": unanswerable_total,
        "unanswerable_passed": unanswerable_passed,
        "failures": failures,
    }


def load_dataset(path: Path) -> list[dict[str, Any]]:
    """Load evaluation questions from a JSON file."""
    if not path.exists():
        raise FileNotFoundError(
            f"Evaluation file not found: {path}. Create it once PDFs are ingested in data/."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"Evaluation file {path} must contain a non-empty JSON list.")
    return data


def print_report(report: dict[str, Any]) -> None:
    """Print summary accuracy metrics and detailed failure cases."""
    print(f"Overall Accuracy: {report['passed']}/{report['total']} ({report['accuracy']:.1f}%)")
    if report["answerable_total"]:
        print(
            f"- Answerable: {report['answerable_passed']}/{report['answerable_total']} "
            f"(citations: {report['citation_passed']}/{report['answerable_total']}, "
            f"answers: {report['semantic_passed']}/{report['answerable_total']})"
        )
    if report["unanswerable_total"]:
        print(
            f"- Unanswerable: {report['unanswerable_passed']}/{report['unanswerable_total']}"
        )

    failures = report["failures"]
    print(f"\nFailures ({len(failures)}):")
    if not failures:
        print("None")
        return

    for fail in failures:
        expected_loc = (
            f"{fail['expected_file']} p.{fail['expected_page']}"
            if fail["answerable"]
            else "N/A (unanswerable)"
        )
        actual_locs = ", ".join(
            f"{s.get('file_name')} p.{s.get('page')}" for s in fail["actual_sources"]
        ) or "None"
        print(f"\n[{fail['id']}] {fail['question']}")
        print(f"  Reasons: {', '.join(fail['reasons'])}")
        print(f"  Expected: {fail['expected_answer']} ({expected_loc})")
        print(f"  Actual:   {fail['actual_answer']} (Sources: {actual_locs})")


def run_self_test() -> None:
    """Verify evaluation scoring, citation checking, and failure listing offline."""
    sample_dataset = [
        {
            "id": 1,
            "question": "When is the library open?",
            "answerable": True,
            "expected_answer": "Monday to Friday 8 AM - 10 PM.",
            "expected_file": "handbook.pdf",
            "expected_page": 4,
        },
        {
            "id": 2,
            "question": "Where are parking permits issued?",
            "answerable": True,
            "expected_answer": "Campus security office.",
            "expected_file": "parking.pdf",
            "expected_page": 2,
        },
        {
            "id": 3,
            "question": "What is the moon's diameter?",
            "answerable": False,
            "expected_answer": None,
            "expected_file": None,
            "expected_page": None,
        },
        {
            "id": 4,
            "question": "Who won the 1990 World Cup?",
            "answerable": False,
            "expected_answer": None,
            "expected_file": None,
            "expected_page": None,
        },
    ]

    class FakeChain:
        def invoke(self, q: str) -> dict[str, Any]:
            if "library" in q:
                return {
                    "answer": "Monday to Friday 8 AM - 10 PM (handbook.pdf, page 4).",
                    "sources": [{"file_name": "handbook.pdf", "page": 4}],
                }
            if "parking" in q:
                return {
                    "answer": "Campus security office (parking.pdf, page 9).",
                    "sources": [{"file_name": "parking.pdf", "page": 9}],
                }
            if "moon" in q:
                return {"answer": NOT_FOUND_MESSAGE, "sources": []}
            return {
                "answer": "Germany won.",
                "sources": [{"file_name": "handbook.pdf", "page": 1}],
            }

    def fake_judge(question: str, expected: str, actual: str) -> bool:
        return expected.rstrip(".") in actual

    report = evaluate_dataset(sample_dataset, FakeChain(), fake_judge)
    assert report["total"] == 4
    assert report["passed"] == 2
    assert report["accuracy"] == 50.0
    assert report["answerable_passed"] == 1
    assert report["citation_passed"] == 1
    assert report["semantic_passed"] == 2
    assert report["unanswerable_passed"] == 1
    assert len(report["failures"]) == 2
    assert report["failures"][0]["id"] == 2
    assert report["failures"][0]["reasons"] == ["missing_or_wrong_citation"]
    assert report["failures"][1]["id"] == 4
    assert "failed_to_decline_unanswerable" in report["failures"][1]["reasons"]

    print_report(report)
    print("\nEvaluation self-test passed.")


def main() -> int:
    """Run evaluation on eval_questions.json or execute the offline self-test."""
    parser = argparse.ArgumentParser(description="Evaluate the College Help Assistant.")
    parser.add_argument(
        "--file",
        type=Path,
        default=DEFAULT_EVAL_FILE,
        help="Path to the evaluation JSON file (default: eval_questions.json).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run offline self-test of evaluate.py scoring and failure reporting.",
    )
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    try:
        dataset = load_dataset(args.file)
        settings = get_settings()
        chain = create_default_chain(settings=settings)
        judge_fn = build_judge_fn(settings)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Cannot run evaluation: {exc}", file=sys.stderr)
        return 1

    report = evaluate_dataset(dataset, chain, judge_fn)
    print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
