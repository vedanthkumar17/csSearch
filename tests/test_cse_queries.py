"""Evaluation and regression test suite for 30 CSE search queries.

Checks the `/search` endpoint's `best_answer` card against the expected
canonical top result, inspects the top 3 `results` list items and `related`
variants for each query.
"""
import os
import sys
import unittest

from fastapi.testclient import TestClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.main import app  # noqa: E402

# 30 CSE queries (20 original + 10 new including "how to"/error and aliases)
# and their expected canonical top result (source, title).
CSE_QUERIES: list[tuple[str, str, str]] = [
    ("stack", "wikipedia", "Stack (abstract data type)"),
    ("queue", "wikipedia", "Queue (abstract data type)"),
    ("linked list", "wikipedia", "Linked list"),
    ("tree", "wikipedia", "Tree (abstract data type)"),
    ("binary search tree", "wikipedia", "Binary search tree"),
    ("hash table", "wikipedia", "Hash table"),
    ("graph", "wikipedia", "Graph (abstract data type)"),
    ("heap", "wikipedia", "Heap (data structure)"),
    ("b-tree", "wikipedia", "B-tree"),
    ("avl tree", "wikipedia", "AVL tree"),
    ("quicksort", "wikipedia", "Quicksort"),
    ("merge sort", "wikipedia", "Merge sort"),
    ("dijkstra", "wikipedia", "Dijkstra's algorithm"),
    ("breadth first search", "wikipedia", "Breadth-first search"),
    ("depth first search", "wikipedia", "Depth-first search"),
    ("dynamic programming", "wikipedia", "Dynamic programming"),
    ("operating system", "wikipedia", "Operating system"),
    ("virtual memory", "wikipedia", "Virtual memory"),
    ("deadlock", "wikipedia", "Deadlock (computer science)"),
    ("tcp", "wikipedia", "Transmission Control Protocol"),
    # 10 new queries: "how to"/error queries and CS aliases
    ("how to show tables in postgresql", "stackoverflow", "How to show tables in PostgreSQL?"),
    ("how to remove an element from a list by index", "stackoverflow", "How to remove an element from a list by index"),
    ("how to check if the string is empty in python", "stackoverflow", "How to check if the string is empty in Python?"),
    ("how to resolve attempted relative import error in python", "stackoverflow", "How to resolve the Python error 'attempted relative import'"),
    ("how to fix UnsupportedClassVersionError in java", "stackoverflow", "How to fix java.lang.UnsupportedClassVersionError: Unsupported major.minor version"),
    ("bfs", "wikipedia", "Breadth-first search"),
    ("dfs", "wikipedia", "Depth-first search"),
    ("bst", "wikipedia", "Binary search tree"),
    ("os", "wikipedia", "Operating system"),
    ("dns", "wikipedia", "Domain Name System"),
]


def evaluate_queries(client: TestClient) -> list[dict]:
    """Run all 20 CSE queries against `/search` and collect structured results."""
    outcomes = []
    for query, exp_source, exp_title in CSE_QUERIES:
        resp = client.get("/search", params={"q": query})
        data = resp.json() if resp.status_code == 200 else {}
        best = data.get("best_answer")
        results = data.get("results") or []
        top3 = results[:3]

        best_match = (
            best is not None
            and best.get("source") == exp_source
            and best.get("title") == exp_title
        )
        in_top3 = any(
            r.get("source") == exp_source and r.get("title") == exp_title
            for r in top3
        )
        outcomes.append({
            "query": query,
            "status_code": resp.status_code,
            "expected": (exp_source, exp_title),
            "best_answer": (best.get("source"), best.get("title")) if best else None,
            "related": [r.get("title") for r in (data.get("related") or [])],
            "top3": [(r.get("source"), r.get("title")) for r in top3],
            "passed": resp.status_code == 200 and best_match,
            "in_top3": in_top3,
        })
    return outcomes


class TestCSEQueries(unittest.TestCase):
    """Verify each of the 30 CSE queries returns the expected top result."""

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_expected_top_results(self):
        outcomes = evaluate_queries(self.client)
        for item in outcomes:
            with self.subTest(query=item["query"]):
                self.assertEqual(item["status_code"], 200)
                self.assertEqual(
                    item["best_answer"],
                    item["expected"],
                    msg=(
                        f"query={item['query']!r} expected best_answer={item['expected']}, "
                        f"got best_answer={item['best_answer']}, top3={item['top3']}"
                    ),
                )

    def test_variants_shown_under_related(self):
        resp = self.client.get("/search", params={"q": "stack"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        related_titles = [r["title"] for r in data.get("related", [])]
        result_titles = [r["title"] for r in data.get("results", [])]
        self.assertIn("Call stack", related_titles)
        self.assertIn("Call stack", result_titles)

    def test_howto_error_top3_relevant(self):
        resp = self.client.get(
            "/search",
            params={"q": "how to resolve attempted relative import error in python"},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        top3 = (data.get("results") or [])[:3]
        self.assertEqual(len(top3), 3)
        for item in top3:
            self.assertEqual(item["source"], "stackoverflow")
            title_low = item["title"].lower()
            self.assertTrue(
                "relative" in title_low and "import" in title_low,
                msg=f"Unexpected irrelevant top3 result: {item['title']!r}",
            )


def main() -> int:
    client = TestClient(app)
    outcomes = evaluate_queries(client)
    passed = sum(1 for o in outcomes if o["passed"])
    total = len(outcomes)

    print(f"CSE Query Evaluation: {passed}/{total} passed (best_answer == expected)\n")
    for idx, o in enumerate(outcomes, 1):
        mark = "PASS" if o["passed"] else "FAIL"
        print(f"{idx:2d}. [{mark}] {o['query']!r}")
        print(f"    expected   : {o['expected']}")
        print(f"    best_answer: {o['best_answer']}")
        print(f"    related    : {o['related']}")
        print(f"    top3       : {o['top3']}")
        if not o["passed"] and o["in_top3"]:
            print("    note       : expected result appeared in top 3 list instead of best_answer")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
