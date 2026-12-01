
import logging
from typing import Any

from app.rag.hierarchical_retriever import HierarchicalRetriever
from app.rag.reranker import CrossEncoderReranker


logger = logging.getLogger(__name__)


class HierarchicalRerankerPipeline:
    """
    Connects the existing hierarchical retriever
    with the Cross-Encoder reranker.

    Existing retrieval files remain unchanged.
    """

    def __init__(
        self,
        candidate_k: int = 20,
        final_top_k: int = 5,
    ):
        if candidate_k < 1:
            raise ValueError("candidate_k must be at least 1.")

        if final_top_k < 1:
            raise ValueError("final_top_k must be at least 1.")

        self.candidate_k = candidate_k
        self.final_top_k = final_top_k

        self.retriever = HierarchicalRetriever()
        self.reranker = CrossEncoderReranker()

    @staticmethod
    def _prepare_reranker_records(
        results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Restore searchable context for reranking.

        HierarchicalRetriever.search() removes searchable_text
        from its public results. We reconstruct it here using
        the returned text and metadata.
        """

        prepared_records = []

        for result in results:
            record = dict(result)

            section_path = result.get("section_path") or []

            if isinstance(section_path, list):
                section_text = " > ".join(
                    str(section) for section in section_path
                )
            else:
                section_text = str(section_path)

            searchable_text = " ".join(
                str(value)
                for value in [
                    result.get("document_name", ""),
                    result.get("document_id", ""),
                    section_text,
                    result.get("context_type", ""),
                    result.get("record_type", ""),
                    result.get("recipe_name") or "",
                    result.get("text", ""),
                ]
                if value
            )

            record["searchable_text"] = searchable_text

            prepared_records.append(record)

        return prepared_records

    def search(
        self,
        query: str,
        candidate_k: int | None = None,
        final_top_k: int | None = None,
    ) -> dict[str, Any]:
        """
        Retrieve candidates first, then rerank them.
        """

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        candidate_limit = (
            candidate_k if candidate_k is not None
            else self.candidate_k
        )

        final_limit = (
            final_top_k if final_top_k is not None
            else self.final_top_k
        )

        if candidate_limit < 1 or final_limit < 1:
            raise ValueError("Both limits must be at least 1.")

        # 1. Retrieve candidates from the document tree.
        retrieved_results = self.retriever.search(
            query=query,
            top_k=candidate_limit,
        )

        if not retrieved_results:
            return {
                "query": query,
                "retrieved_count": 0,
                "reranked_count": 0,
                "results": [],
                "retrieved_results": [],
            }

        # 2. Prepare records with full searchable context.
        reranker_records = self._prepare_reranker_records(
            retrieved_results
        )

        # 3. Rerank retrieved candidates.
        reranked_results = self.reranker.rerank(
            query=query,
            documents=reranker_records,
            top_k=final_limit,
        )

        return {
            "query": query,
            "retrieved_count": len(retrieved_results),
            "reranked_count": len(reranked_results),
            "results": reranked_results,
            "retrieved_results": retrieved_results,
        }


def print_results(
    title: str,
    results: list[dict[str, Any]],
    show_rerank_scores: bool = False,
) -> None:

    print("\n" + "=" * 85)
    print(title)
    print("=" * 85)

    if not results:
        print("No relevant results found.")
        return

    for rank, result in enumerate(results, start=1):

        print(f"\nRANK: {rank}")
        print(f"Record ID: {result.get('record_id')}")
        print(f"Record Type: {result.get('record_type')}")
        print(f"Context Type: {result.get('context_type')}")
        print(f"Document: {result.get('document_name')}")
        print(f"Document ID: {result.get('document_id')}")
        print(f"Page: {result.get('page_number')}")
        print(f"Original Retrieval Score: {result.get('score')}")

        if show_rerank_scores:
            print(
                "Cross-Encoder Score:",
                result.get("rerank_score"),
            )

            print(
                "Display Score (0-1):",
                result.get("rerank_score_0_1"),
            )

            print(
                "Rerank Position:",
                result.get("rerank_rank"),
            )

        print("Text:")
        print(result.get("text", "")[:1000])


def main():

    logging.basicConfig(level=logging.INFO)

    pipeline = HierarchicalRerankerPipeline(
        candidate_k=20,
        final_top_k=5,
    )

    test_queries = [
        "What is the price of Chocolate Fudge Cake?",
        "Which allergens are present in Chicken Patty?",
        "What are the ingredients of Milk Bread?",
        "What are the ingredients of Chocolate Fudge Cake?",
        "Who approves a purchase of PKR 70,000?",
    ]

    for query in test_queries:

        print("\n\n" + "#" * 85)
        print("QUERY:", query)
        print("#" * 85)

        output = pipeline.search(query)

        print(
            "\nRetrieved candidates:",
            output["retrieved_count"],
        )

        print(
            "Final reranked results:",
            output["reranked_count"],
        )

        # Original hierarchical ranking.
        print_results(
            title="BEFORE RERANKING - HIERARCHICAL RESULTS",
            results=output["retrieved_results"][:5],
        )

        # Cross-Encoder ranking.
        print_results(
            title="AFTER RERANKING - CROSS-ENCODER RESULTS",
            results=output["results"],
            show_rerank_scores=True,
        )

    print("\nRERANKER INTEGRATION TEST COMPLETED.")


if __name__ == "__main__":
    main()
