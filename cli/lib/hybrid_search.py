import os

from .keyword_search import InvertedIndex
from .semantic_search import ChunkedSemanticSearch


def normalize(scores: list[float]) -> list[float]:
    if not scores:
        return []
    min_s, max_s = min(scores), max(scores)
    if min_s == max_s:
        return [1.0] * len(scores)
    return [(s - min_s) / (max_s - min_s) for s in scores]


def hybrid_score(bm25_score: float, semantic_score: float, alpha: float = 0.5) -> float:
    return alpha * bm25_score + (1 - alpha) * semantic_score


def rrf_score(rank: int, k: int = 60) -> float:
    return 1 / (k + rank)


class HybridSearch:
    def __init__(self, documents):
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        if not os.path.exists(self.idx.index_path):
            self.idx.build()
            self.idx.save()
        self.idx.load()

    def _bm25_search(self, query, limit):
        return self.idx.bm25_search(query, limit)

    def weighted_search(self, query: str, alpha: float, limit: int = 5) -> list[dict]:
        fetch = limit * 500

        bm25_results = self._bm25_search(query, fetch)
        semantic_results = self.semantic_search.search_chunks(query, fetch)

        # Normalize scores
        bm25_norm = normalize([score for _, _, score in bm25_results])
        sem_norm = normalize([r["score"] for r in semantic_results])

        # Build per-document score maps
        scores: dict[int, dict] = {}

        for (doc_id, doc, _), norm_score in zip(bm25_results, bm25_norm):
            scores[doc_id] = {
                "doc": doc,
                "bm25": norm_score,
                "semantic": 0.0,
            }

        for result, norm_score in zip(semantic_results, sem_norm):
            doc_id = result["id"]
            if doc_id in scores:
                scores[doc_id]["semantic"] = norm_score
            else:
                doc = self.semantic_search.document_map.get(doc_id, {})
                scores[doc_id] = {
                    "doc": doc,
                    "bm25": 0.0,
                    "semantic": norm_score,
                }

        # Compute hybrid score and sort
        ranked = sorted(
            scores.items(),
            key=lambda kv: hybrid_score(kv[1]["bm25"], kv[1]["semantic"], alpha),
            reverse=True,
        )

        results = []
        for doc_id, entry in ranked[:limit]:
            doc = entry["doc"]
            h_score = hybrid_score(entry["bm25"], entry["semantic"], alpha)
            description = doc.get("description", "")
            results.append({
                "id": doc_id,
                "title": doc.get("title", ""),
                "description": description[:100],
                "hybrid_score": h_score,
                "bm25_score": entry["bm25"],
                "semantic_score": entry["semantic"],
            })
        return results

    def rrf_search(self, query: str, k: int = 60, limit: int = 10) -> list[dict]:
        fetch = limit * 500

        bm25_results = self._bm25_search(query, fetch)
        semantic_results = self.semantic_search.search_chunks(query, fetch)

        scores: dict[int, dict] = {}

        for rank, (doc_id, doc, _) in enumerate(bm25_results, 1):
            scores[doc_id] = {
                "doc": doc,
                "bm25_rank": rank,
                "semantic_rank": None,
                "rrf": rrf_score(rank, k),
            }

        for rank, result in enumerate(semantic_results, 1):
            doc_id = result["id"]
            if doc_id in scores:
                scores[doc_id]["semantic_rank"] = rank
                scores[doc_id]["rrf"] += rrf_score(rank, k)
            else:
                doc = self.semantic_search.document_map.get(doc_id, {})
                scores[doc_id] = {
                    "doc": doc,
                    "bm25_rank": None,
                    "semantic_rank": rank,
                    "rrf": rrf_score(rank, k),
                }

        ranked = sorted(scores.items(), key=lambda kv: kv[1]["rrf"], reverse=True)[:limit]

        return [
            {
                "id": doc_id,
                "title": entry["doc"].get("title", ""),
                "description": entry["doc"].get("description", "")[:100],
                "rrf_score": entry["rrf"],
                "bm25_rank": entry["bm25_rank"],
                "semantic_rank": entry["semantic_rank"],
            }
            for doc_id, entry in ranked
        ]
