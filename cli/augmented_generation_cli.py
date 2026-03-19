import argparse

from lib.hybrid_search import HybridSearch
from lib.llm import _complete
from lib.search_utils import load_movies


def main():
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser(
        "rag", help="Perform RAG (search + generate answer)"
    )
    rag_parser.add_argument("query", type=str, help="Search query for RAG")

    summarize_parser = subparsers.add_parser("summarize", help="Summarize search results")
    summarize_parser.add_argument("query", type=str, help="Search query")
    summarize_parser.add_argument("--limit", type=int, default=5, help="Number of results to summarize")

    citations_parser = subparsers.add_parser("citations", help="Answer query with cited sources")
    citations_parser.add_argument("query", type=str, help="Search query")
    citations_parser.add_argument("--limit", type=int, default=5, help="Number of results to use")

    question_parser = subparsers.add_parser("question", help="Answer a question conversationally")
    question_parser.add_argument("question", type=str, help="Question to answer")
    question_parser.add_argument("--limit", type=int, default=5, help="Number of results to use")

    args = parser.parse_args()

    match args.command:
        case "rag":
            query = args.query

            documents = load_movies()
            hs = HybridSearch(documents)
            results = hs.rrf_search(query, k=60, limit=5)

            docs = "\n".join(
                f"- {r['title']}: {r['description']}" for r in results
            )

            prompt = f"""Answer the question or provide information based on the provided documents. This should be tailored to Hoopla users. Hoopla is a movie streaming service.

Query: {query}

Documents:
{docs}

Provide a comprehensive answer that addresses the query:"""

            print("Search Results:")
            for r in results:
                print(f"  - {r['title']}")

            print("\nRAG Response:")
            print(_complete(prompt))

        case "summarize":
            query = args.query

            documents = load_movies()
            hs = HybridSearch(documents)
            results = hs.rrf_search(query, k=60, limit=args.limit)

            results_text = "\n".join(
                f"- {r['title']}: {r['description']}" for r in results
            )

            prompt = f"""
Provide information useful to this query by synthesizing information from multiple search results in detail.
The goal is to provide comprehensive information so that users know what their options are.
Your response should be information-dense and concise, with several key pieces of information about the genre, plot, etc. of each movie.
This should be tailored to Hoopla users. Hoopla is a movie streaming service.
Query: {query}
Search Results:
{results_text}
Provide a comprehensive 3–4 sentence answer that combines information from multiple sources:
"""

            print("Search Results:")
            for r in results:
                print(f"  - {r['title']}")

            print("\nLLM Summary:")
            print(_complete(prompt))

        case "citations":
            query = args.query

            documents = load_movies()
            hs = HybridSearch(documents)
            results = hs.rrf_search(query, k=60, limit=args.limit)

            docs = "\n".join(
                f"{i}. {r['title']}: {r['description']}" for i, r in enumerate(results, 1)
            )

            prompt = f"""Answer the question or provide information based on the provided documents.

This should be tailored to Hoopla users. Hoopla is a movie streaming service.

If not enough information is available to give a good answer, say so but give as good of an answer as you can while citing the sources you have.

Query: {query}

Documents:
{docs}

Instructions:
- Provide a comprehensive answer that addresses the query
- Cite sources using [1], [2], etc. format when referencing information
- If sources disagree, mention the different viewpoints
- If the answer isn't in the documents, say "I don't have enough information"
- Be direct and informative

Answer:"""

            print("Search Results:")
            for r in results:
                print(f"  - {r['title']}")

            print("\nLLM Answer:")
            print(_complete(prompt))

        case "question":
            question = args.question

            documents = load_movies()
            hs = HybridSearch(documents)
            results = hs.rrf_search(question, k=60, limit=args.limit)

            doc_map = {d["id"]: d for d in documents}
            context = "\n\n".join(
                f"[{i}] {r['title']}:\n{doc_map[r['id']]['description']}"
                for i, r in enumerate(results, 1)
            )

            prompt = f"""Answer the user's question based on the provided movies available on Hoopla.

This should be tailored to Hoopla users. Hoopla is a movie streaming service.

Question: {question}

Documents:
{context}

Instructions:
- Answer directly and conversationally
- Be casual and conversational
- Don't be cringe or hype-y
- Talk like a normal person would in a chat conversation

Answer:"""

            print("Search Results:")
            for r in results:
                print(f"  - {r['title']}")

            print("\nAnswer:")
            print(_complete(prompt))

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
