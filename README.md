# rag-search-engine

A modular, CLI-based search engine implementing multiple retrieval strategies — from classical BM25 to semantic embeddings, hybrid fusion, multimodal (image) search, and LLM-augmented generation.

Built with Python 3.12, managed with `uv`.

---

## Features

- **BM25 keyword search** — inverted index with tunable `k1` and `b` parameters
- **Semantic search** — sentence-transformer embeddings with cosine similarity
- **Chunked semantic search** — sentence-level chunking for finer-grained retrieval
- **Hybrid search** — combine BM25 and semantic scores via alpha weighting or Reciprocal Rank Fusion (RRF)
- **Multimodal search** — CLIP-based image-to-document matching
- **Query enhancement** — LLM-powered spell correction, query rewriting, and expansion
- **Result reranking** — individual, batch, or cross-encoder LLM reranking
- **RAG pipeline** — retrieve, augment, and generate answers with citations via an LLM
- **Evaluation framework** — Precision@k, Recall@k, and F1 against a golden dataset

---

## Architecture

```
cli/
├── keyword_search_cli.py       # BM25 keyword search
├── semantic_search_cli.py      # Vector/semantic search
├── hybrid_search_cli.py        # Hybrid (BM25 + semantic) search
├── multimodal_search_cli.py    # Image-based search
├── augmented_generation_cli.py # RAG with LLM generation
├── evaluation_cli.py           # Evaluation against golden dataset
├── describe_image_cli.py       # Vision-based query rewriting
└── lib/
    ├── constants.py            # BM25 hyperparameters
    ├── search_utils.py         # Data loading, tokenization, stopwords
    ├── inverted_index.py       # BM25 index build, cache, and search
    ├── keyword_search.py       # High-level keyword search commands
    ├── semantic_search.py      # Embedding generation and cosine search
    ├── hybrid_search.py        # Weighted and RRF fusion
    ├── multimodal_search.py    # CLIP image search
    └── llm.py                  # OpenRouter LLM client (rewrite, rerank, generate)
```

**Data flow (keyword):** `keyword_search_cli.py` → `lib/keyword_search.py` → `lib/inverted_index.py` → `lib/search_utils.py` → `data/movies.json`

Built indices and embeddings are cached under `cache/` so they only need to be computed once.

---

## Requirements

- Python 3.12+
- [`uv`](https://github.com/astral-sh/uv) (recommended) or pip
- An [OpenRouter](https://openrouter.ai) API key for LLM features

---

## Setup

```bash
git clone https://github.com/your-username/rag-search-engine.git
cd rag-search-engine

# Install dependencies
uv sync
```

### Environment variables

Create a `.env` file in the project root:

```env
OPEN_ROUTER_API_KEY=your_key_here
```

### Data

Provide a `data/movies.json` file with the following shape:

```json
{
  "movies": [
    {
      "id": 1,
      "title": "Movie Title",
      "description": "Full text description of the movie..."
    }
  ]
}
```

`data/movies.json` is gitignored — you supply your own dataset.

---

## Usage

All CLIs must be run from the `cli/` directory due to relative package imports.

```bash
cd cli
```

### Keyword / BM25 search

```bash
# Build the inverted index (run once)
python keyword_search_cli.py build

# BM25 search
python keyword_search_cli.py bm25search "animated bear adventure" --limit 5

# Inspect individual BM25 components
python keyword_search_cli.py bm25tf <doc_id> <term>
python keyword_search_cli.py bm25idf <term>
python keyword_search_cli.py tfidf <doc_id> <term>
```

### Semantic search

```bash
# Build embeddings (run once; cached to cache/)
python semantic_search_cli.py verify_embeddings
python semantic_search_cli.py embed_chunks

# Search
python semantic_search_cli.py search "dinosaur theme park" --limit 5
python semantic_search_cli.py search_chunked "romantic wedding comedy" --limit 5
```

### Hybrid search

```bash
# Weighted combination (alpha=0 → pure BM25, alpha=1 → pure semantic)
python hybrid_search_cli.py weighted-search "zombie survival horror" --alpha 0.6 --limit 5

# Reciprocal Rank Fusion
python hybrid_search_cli.py rrf-search "superhero saves world" --limit 5

# With query enhancement and reranking
python hybrid_search_cli.py rrf-search "wizzard magic school" \
  --enhance spell \
  --rerank-method batch \
  --debug
```

### Multimodal (image) search

```bash
python multimodal_search_cli.py image_search /path/to/image.jpg
```

### RAG — augmented generation

```bash
# Retrieve and generate an answer
python augmented_generation_cli.py rag "What are some good bear movies for kids?"

# Summarize results
python augmented_generation_cli.py summarize "classic zombie films" --limit 5

# Answer with cited sources
python augmented_generation_cli.py citations "sci-fi space opera"

# Conversational Q&A
python augmented_generation_cli.py question "Which Jurassic Park sequel is considered the best?"
```

### Evaluation

```bash
python evaluation_cli.py
```

Runs the bundled golden dataset (10 test queries) and reports Precision@k, Recall@k, and F1 for the configured search strategy.

---

## Configuration

BM25 hyperparameters are in `cli/lib/constants.py`:

```python
BM25_K1 = 1.5   # Term frequency saturation
BM25_B  = 0.75  # Document length normalization
```

The default LLM is `google/gemma-3n-e4b-it:free` via OpenRouter, with automatic fallback and exponential backoff on rate limits. Swap models in `cli/lib/llm.py`.

The default embedding model is `all-MiniLM-L6-v2` (384 dimensions) from `sentence-transformers`. Image search uses `clip-ViT-B-32`.

---

## Cache

After building indices and embeddings, the `cache/` directory holds:

| File | Contents |
|---|---|
| `index.pkl` | Inverted index (term → doc ID set) |
| `docmap.pkl` | Full movie objects |
| `term_frequencies.pkl` | Per-document term counters |
| `doc_lengths.pkl` | Token counts per document |
| `movie_embeddings.npy` | Full-document semantic embeddings |
| `chunk_embeddings.npy` | Sentence-chunk embeddings |
| `chunk_metadata.json` | Chunk-to-movie mapping |

Delete any of these files to force a rebuild on next run.

---

## Contributing

Contributions are welcome. Open an issue to discuss a change before submitting a PR for anything significant.

---

## License

[MIT](LICENSE)
