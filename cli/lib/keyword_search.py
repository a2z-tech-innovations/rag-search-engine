from .constants import BM25_B, BM25_K1
from .inverted_index import InvertedIndex  # re-exported for convenience
from .search_utils import DEFAULT_SEARCH_LIMIT, tokenize_string


def bm25_tf_command(doc_id: int, term: str, k1: float = BM25_K1, b: float = BM25_B) -> float:
    idx = InvertedIndex()
    idx.load()
    return idx.get_bm25_tf(doc_id, term, k1, b)


def bm25_idf_command(term: str) -> float:
    idx = InvertedIndex()
    idx.load()
    return idx.get_bm25_idf(term)


def search_command(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[dict]:
    idx = InvertedIndex()
    try:
        idx.load()
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return []

    query_tokens = tokenize_string(query)
    seen = set()
    results = []
    for token in query_tokens:
        for doc_id in idx.get_documents(token):
            if doc_id not in seen:
                seen.add(doc_id)
                results.append((doc_id, idx.docmap[doc_id]))
                if len(results) >= limit:
                    return results
    return results
