import argparse
import json
import os

from lib.hybrid_search import HybridSearch
from lib.search_utils import load_movies

GOLDEN_DATASET_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "data", "golden_dataset.json"
)


def main():
    parser = argparse.ArgumentParser(description="Search Evaluation CLI")
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of results to evaluate (k for precision@k, recall@k)",
    )

    args = parser.parse_args()
    limit = args.limit

    with open(GOLDEN_DATASET_PATH) as f:
        golden = json.load(f)

    documents = load_movies()
    hs = HybridSearch(documents)

    print(f"k={limit}\n")

    for test_case in golden["test_cases"]:
        query = test_case["query"]
        relevant_docs = set(test_case["relevant_docs"])

        results = hs.rrf_search(query, k=60, limit=limit)
        retrieved_titles = [r["title"] for r in results]

        relevant_retrieved = sum(1 for t in retrieved_titles if t in relevant_docs)
        precision = relevant_retrieved / limit if limit else 0.0
        recall = relevant_retrieved / len(relevant_docs) if relevant_docs else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) else 0.0

        print(f"- Query: {query}")
        print(f"  - Precision@{limit}: {precision:.4f}")
        print(f"  - Recall@{limit}: {recall:.4f}")
        print(f"  - F1 Score: {f1:.4f}")
        print(f"  - Retrieved: {', '.join(retrieved_titles)}")
        print(f"  - Relevant: {', '.join(relevant_docs)}")
        print()


if __name__ == "__main__":
    main()
