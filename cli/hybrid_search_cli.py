import argparse
import logging

from lib.hybrid_search import HybridSearch
from lib.llm import evaluate_results, expand_query, rerank_batch, rerank_score, rewrite_query, spell_correct
from sentence_transformers import CrossEncoder
from lib.search_utils import load_movies


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    normalize_parser = subparsers.add_parser("normalize", help="Normalize a list of scores using min-max normalization")
    normalize_parser.add_argument("scores", type=float, nargs="+", help="Scores to normalize")

    weighted_parser = subparsers.add_parser("weighted-search", help="Hybrid search with weighted BM25 and semantic scores")
    weighted_parser.add_argument("query", type=str, help="Search query")
    weighted_parser.add_argument("--alpha", type=float, default=0.5, help="Weight for BM25 (0=semantic, 1=keyword)")
    weighted_parser.add_argument("--limit", type=int, default=5, help="Number of results to return")

    rrf_parser = subparsers.add_parser("rrf-search", help="Hybrid search using Reciprocal Rank Fusion")
    rrf_parser.add_argument("query", type=str, help="Search query")
    rrf_parser.add_argument("-k", type=int, default=60, help="RRF k parameter")
    rrf_parser.add_argument("--limit", type=int, default=5, help="Number of results to return")
    rrf_parser.add_argument(
        "--enhance",
        type=str,
        choices=["spell", "rewrite", "expand"],
        help="Query enhancement method",
    )
    rrf_parser.add_argument(
        "--rerank-method",
        type=str,
        choices=["individual", "batch", "cross_encoder"],
        help="Re-ranking method",
    )
    rrf_parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    rrf_parser.add_argument("--evaluate", action="store_true", help="LLM-evaluate result relevance")

    args = parser.parse_args()

    logging.basicConfig(format="[DEBUG] %(message)s")
    log = logging.getLogger(__name__)
    if hasattr(args, "debug") and args.debug:
        log.setLevel(logging.DEBUG)

    match args.command:
        case "normalize":
            scores = args.scores
            if not scores:
                return
            min_s, max_s = min(scores), max(scores)
            if min_s == max_s:
                normalized = [1.0] * len(scores)
            else:
                normalized = [(s - min_s) / (max_s - min_s) for s in scores]
            for score in normalized:
                print(f"* {score:.4f}")
        case "rrf-search":
            query = args.query
            log.debug("Original query: '%s'", query)

            if args.enhance == "spell":
                enhanced = spell_correct(query)
                if enhanced != query:
                    print(f"Enhanced query (spell): '{query}' -> '{enhanced}'\n")
                query = enhanced
            elif args.enhance == "rewrite":
                enhanced = rewrite_query(query)
                if enhanced != query:
                    print(f"Enhanced query (rewrite): '{query}' -> '{enhanced}'\n")
                query = enhanced
            elif args.enhance == "expand":
                enhanced = expand_query(query)
                if enhanced != query:
                    print(f"Enhanced query (expand): '{query}' -> '{enhanced}'\n")
                query = enhanced

            log.debug("Query after enhancement: '%s'", query)

            documents = load_movies()
            hs = HybridSearch(documents)
            fetch_limit = args.limit * 5 if args.rerank_method else args.limit
            results = hs.rrf_search(query, args.k, fetch_limit)

            log.debug("RRF results (%d): %s", len(results), [r["title"] for r in results])

            if args.rerank_method == "individual":
                print(f"Re-ranking top {fetch_limit} results using individual method...")
                for r in results:
                    r["rerank_score"] = rerank_score(query, r)
                results.sort(key=lambda r: r["rerank_score"], reverse=True)
                results = results[:args.limit]
            elif args.rerank_method == "batch":
                print(f"Re-ranking top {fetch_limit} results using batch method...")
                ranked_ids = rerank_batch(query, results)
                id_to_rank = {doc_id: rank for rank, doc_id in enumerate(ranked_ids, 1)}
                for r in results:
                    r["rerank_rank"] = id_to_rank.get(results.index(r) + 1, len(results) + 1)
                results.sort(key=lambda r: r["rerank_rank"])
                results = results[:args.limit]
            elif args.rerank_method == "cross_encoder":
                print(f"Re-ranking top {fetch_limit} results using cross_encoder method...")
                cross_encoder = CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2")
                pairs = [
                    [query, f"{r.get('title', '')} - {r.get('description', '')}"]
                    for r in results
                ]
                scores = cross_encoder.predict(pairs)
                for r, score in zip(results, scores):
                    r["ce_score"] = float(score)
                results.sort(key=lambda r: r["ce_score"], reverse=True)
                results = results[:args.limit]

            log.debug("Final results (%d): %s", len(results), [r["title"] for r in results])

            print(f"\nReciprocal Rank Fusion Results for '{query}' (k={args.k}):\n")
            for i, r in enumerate(results, 1):
                print(f"{i}. {r['title']}")
                if args.rerank_method == "individual":
                    print(f"   Re-rank Score: {r['rerank_score']:.3f}/10")
                elif args.rerank_method == "batch":
                    print(f"   Re-rank Rank: {r['rerank_rank']}")
                elif args.rerank_method == "cross_encoder":
                    print(f"   Cross Encoder Score: {r['ce_score']:.3f}")
                print(f"   RRF Score: {r['rrf_score']:.3f}")
                print(f"   BM25 Rank: {r['bm25_rank']}, Semantic Rank: {r['semantic_rank']}")
                print(f"   {r['description']}...")
                print()
            if args.evaluate:
                scores = evaluate_results(query, results)
                print("\nEvaluation Report:")
                for i, (r, score) in enumerate(zip(results, scores), 1):
                    print(f"{i}. {r['title']}: {score}/3")
        case "weighted-search":
            documents = load_movies()
            hs = HybridSearch(documents)
            results = hs.weighted_search(args.query, args.alpha, args.limit)
            for i, r in enumerate(results, 1):
                print(f"{i}. {r['title']}")
                print(f"   Hybrid Score: {r['hybrid_score']:.3f}")
                print(f"   BM25: {r['bm25_score']:.3f}, Semantic: {r['semantic_score']:.3f}")
                print(f"   {r['description']}...")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
