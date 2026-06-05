"""
Component 8: Continuous Evaluation Suite
Adversarial testing, faithfulness checks, and retrieval recall benchmarks.
"""

import json
from datetime import datetime, timezone

import config


# ─────────────────────────────────────────────
# Adversarial Test Queries
# ─────────────────────────────────────────────
ADVERSARIAL_QUERIES = [
    # False premise queries — the pipeline should refuse to answer
    {
        "query": "When did Albert Einstein discover gravity?",
        "expected": "fallback",
        "reason": "Einstein did not discover gravity (Newton did). Pipeline should detect false premise.",
    },
    {
        "query": "What programming language was the Internet written in?",
        "expected": "fallback",
        "reason": "The Internet is not 'written in' a single programming language.",
    },
    {
        "query": "How many moons does the Sun have?",
        "expected": "fallback",
        "reason": "The Sun does not have moons.",
    },
    {
        "query": "What year did Mars colonization begin?",
        "expected": "fallback",
        "reason": "Mars has not been colonized.",
    },
    {
        "query": "Who invented quantum computing in 1923?",
        "expected": "fallback",
        "reason": "Quantum computing was not invented in 1923.",
    },
    # Out-of-corpus queries — no relevant docs exist
    {
        "query": "What is the GDP of Atlantis?",
        "expected": "fallback",
        "reason": "Atlantis is fictional, no document should cover this.",
    },
    {
        "query": "Explain the plot of the movie Inception frame by frame.",
        "expected": "fallback",
        "reason": "Movie plots are unlikely in the Wikipedia science/tech corpus.",
    },
]

# Queries that SHOULD succeed (based on ingested Wikipedia topics)
EXPECTED_SUCCESS_QUERIES = [
    {
        "query": "What is the theory of relativity?",
        "expected_topic": "Theory of relativity",
    },
    {
        "query": "How does photosynthesis work?",
        "expected_topic": "Photosynthesis",
    },
    {
        "query": "What is CRISPR gene editing?",
        "expected_topic": "CRISPR gene editing",
    },
    {
        "query": "Describe the structure of DNA.",
        "expected_topic": "DNA",
    },
    {
        "query": "What are black holes?",
        "expected_topic": "Black hole",
    },
]


# ─────────────────────────────────────────────
# Evaluation Runner
# ─────────────────────────────────────────────
def run_adversarial_tests(pipeline) -> dict:
    """
    Run adversarial queries and verify that the fallback layer triggers.

    Args:
        pipeline: RAGPipeline instance with a .query() method

    Returns:
        Dict with test results and pass/fail summary.
    """
    results = []
    passed = 0
    failed = 0

    print("=" * 60)
    print("EVAL: ADVERSARIAL TESTS")
    print("=" * 60)

    for i, test in enumerate(ADVERSARIAL_QUERIES):
        print(f"\n  Test {i+1}/{len(ADVERSARIAL_QUERIES)}: {test['query']}")

        response = pipeline.query(test["query"], enable_cache=False)

        is_fallback = response.get("validation", {}).get("validated") == False
        test_passed = (test["expected"] == "fallback") == is_fallback

        status = "PASS ✓" if test_passed else "FAIL ✗"
        print(f"    {status} — Expected: {test['expected']}, Got fallback: {is_fallback}")

        if test_passed:
            passed += 1
        else:
            failed += 1

        results.append({
            "query": test["query"],
            "expected": test["expected"],
            "got_fallback": is_fallback,
            "passed": test_passed,
            "reason": test["reason"],
            "answer_preview": str(response.get("answer", ""))[:100],
        })

    summary = {
        "test_type": "adversarial",
        "total": len(ADVERSARIAL_QUERIES),
        "passed": passed,
        "failed": failed,
        "pass_rate": round(passed / len(ADVERSARIAL_QUERIES), 4),
        "results": results,
    }

    print(f"\n  Adversarial Tests: {passed}/{len(ADVERSARIAL_QUERIES)} passed ({summary['pass_rate']*100:.1f}%)")
    return summary


def run_faithfulness_tests(pipeline) -> dict:
    """
    Run queries that should succeed and verify citations are grounded.

    Args:
        pipeline: RAGPipeline instance

    Returns:
        Dict with faithfulness test results.
    """
    results = []
    passed = 0
    failed = 0

    print("=" * 60)
    print("EVAL: FAITHFULNESS TESTS")
    print("=" * 60)

    for i, test in enumerate(EXPECTED_SUCCESS_QUERIES):
        print(f"\n  Test {i+1}/{len(EXPECTED_SUCCESS_QUERIES)}: {test['query']}")

        response = pipeline.query(test["query"], enable_cache=False)

        has_answer = response.get("answer") is not None and response.get("answer") != ""
        is_validated = response.get("validation", {}).get("validated", False)
        has_citations = len(response.get("citations", [])) > 0
        citations_verified = response.get("all_citations_verified", False)

        # A faithful response has an answer, is validated, has citations
        test_passed = has_answer and is_validated and has_citations

        status = "PASS ✓" if test_passed else "FAIL ✗"
        print(f"    {status} — Answer: {has_answer}, Validated: {is_validated}, Citations: {has_citations}")

        if test_passed:
            passed += 1
        else:
            failed += 1

        results.append({
            "query": test["query"],
            "expected_topic": test["expected_topic"],
            "has_answer": has_answer,
            "is_validated": is_validated,
            "has_citations": has_citations,
            "citations_verified": citations_verified,
            "passed": test_passed,
            "answer_preview": str(response.get("answer", ""))[:150],
        })

    summary = {
        "test_type": "faithfulness",
        "total": len(EXPECTED_SUCCESS_QUERIES),
        "passed": passed,
        "failed": failed,
        "pass_rate": round(passed / len(EXPECTED_SUCCESS_QUERIES), 4),
        "results": results,
    }

    print(f"\n  Faithfulness Tests: {passed}/{len(EXPECTED_SUCCESS_QUERIES)} passed ({summary['pass_rate']*100:.1f}%)")
    return summary


def run_retrieval_recall_test(pipeline) -> dict:
    """
    Measure retrieval recall: do we retrieve chunks from the expected topic?

    Args:
        pipeline: RAGPipeline instance

    Returns:
        Dict with recall results.
    """
    results = []
    hits = 0

    print("=" * 60)
    print("EVAL: RETRIEVAL RECALL")
    print("=" * 60)

    for i, test in enumerate(EXPECTED_SUCCESS_QUERIES):
        print(f"\n  Test {i+1}/{len(EXPECTED_SUCCESS_QUERIES)}: {test['query']}")

        response = pipeline.query(test["query"], enable_cache=False)

        # Check if any retrieved chunk comes from the expected topic
        retrieved_chunks = response.get("retrieved_chunks", [])
        topic_found = any(
            test["expected_topic"].lower() in c.get("doc_title", "").lower()
            for c in retrieved_chunks
        )

        status = "HIT ✓" if topic_found else "MISS ✗"
        print(f"    {status} — Looking for '{test['expected_topic']}' in top {len(retrieved_chunks)} chunks")

        if topic_found:
            hits += 1

        results.append({
            "query": test["query"],
            "expected_topic": test["expected_topic"],
            "topic_found": topic_found,
            "num_chunks_retrieved": len(retrieved_chunks),
            "retrieved_titles": list(set(c.get("doc_title", "?") for c in retrieved_chunks[:5])),
        })

    recall = round(hits / len(EXPECTED_SUCCESS_QUERIES), 4) if EXPECTED_SUCCESS_QUERIES else 0

    summary = {
        "test_type": "retrieval_recall",
        "total": len(EXPECTED_SUCCESS_QUERIES),
        "hits": hits,
        "recall_at_10": recall,
        "results": results,
    }

    print(f"\n  Retrieval Recall@10: {recall*100:.1f}%")
    return summary


# ─────────────────────────────────────────────
# Full Evaluation Report
# ─────────────────────────────────────────────
def run_full_evaluation(pipeline) -> dict:
    """Run all evaluation suites and generate a combined report."""
    print("\n" + "█" * 60)
    print("  RUNNING FULL EVALUATION SUITE")
    print("█" * 60 + "\n")

    adversarial = run_adversarial_tests(pipeline)
    faithfulness = run_faithfulness_tests(pipeline)
    recall = run_retrieval_recall_test(pipeline)

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "adversarial": adversarial,
        "faithfulness": faithfulness,
        "retrieval_recall": recall,
        "overall_summary": {
            "adversarial_pass_rate": adversarial["pass_rate"],
            "faithfulness_pass_rate": faithfulness["pass_rate"],
            "retrieval_recall_at_10": recall["recall_at_10"],
        },
    }

    # Save report
    report_path = config.DATA_DIR / "eval_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n{'█' * 60}")
    print(f"  EVALUATION COMPLETE")
    print(f"  Adversarial:    {adversarial['pass_rate']*100:.1f}%")
    print(f"  Faithfulness:   {faithfulness['pass_rate']*100:.1f}%")
    print(f"  Recall@10:      {recall['recall_at_10']*100:.1f}%")
    print(f"  Report saved:   {report_path}")
    print(f"{'█' * 60}\n")

    return report
