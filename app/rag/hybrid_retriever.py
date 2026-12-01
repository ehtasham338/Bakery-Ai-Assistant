
import logging

from app.rag.chunking import create_chunks
from app.rag.bm25_retriever import BM25Retriever
from app.rag.vector_store import search_similar_chunks


logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

DEFAULT_TOP_K = 5

DEFAULT_CANDIDATE_K = 15

RRF_K = 60


# ---------------------------------------------------------
# HYBRID RETRIEVER
# ---------------------------------------------------------

class HybridRetriever:
    """
    Combines Vector Search and BM25 Search.

    Uses Reciprocal Rank Fusion (RRF) to combine
    results from both retrieval systems.
    """

    def __init__(self):

        self.bm25_retriever = BM25Retriever()

        self.is_initialized = False

        logger.info("HybridRetriever initialized.")

    # -----------------------------------------------------
    # BUILD RETRIEVAL INDEX
    # -----------------------------------------------------

    def build_index(self, chunks: list[dict]) -> int:
        """
        Build the BM25 index.

        Vector embeddings are already stored in ChromaDB.
        """

        if not chunks:
            raise ValueError("Cannot build index from empty chunks.")

        indexed_count = self.bm25_retriever.build_index(chunks)

        self.is_initialized = True

        logger.info(
            "Hybrid retrieval initialized with %s chunks.",
            indexed_count
        )

        return indexed_count

    # -----------------------------------------------------
    # RECIPROCAL RANK FUSION
    # -----------------------------------------------------

    @staticmethod
    def reciprocal_rank_fusion(
        vector_results: list[dict],
        bm25_results: list[dict],
        top_k: int = DEFAULT_TOP_K
    ) -> list[dict]:
        """
        Merge and rank results using Reciprocal Rank Fusion.

        RRF formula:

        RRF score = 1 / (k + rank)

        Results appearing in both retrieval systems
        receive contributions from both rankings.
        """

        fused_results = {}

        # Process Vector Search results.
        for rank, result in enumerate(vector_results, start=1):

            chunk_id = result["chunk_id"]

            if chunk_id not in fused_results:

                fused_results[chunk_id] = {
                    "chunk_id": chunk_id,
                    "text": result["text"],
                    "metadata": result.get("metadata", {}),
                    "fused_score": 0.0,
                    "retrieval_methods": [],
                    "vector_distance": None,
                    "bm25_score": None,
                    "vector_rank": None,
                    "bm25_rank": None
                }

            item = fused_results[chunk_id]

            item["fused_score"] += 1.0 / (RRF_K + rank)

            item["vector_distance"] = result.get("distance")

            item["vector_rank"] = rank

            item["retrieval_methods"].append("vector")

        # Process BM25 results.
        for rank, result in enumerate(bm25_results, start=1):

            chunk_id = result["chunk_id"]

            if chunk_id not in fused_results:

                fused_results[chunk_id] = {
                    "chunk_id": chunk_id,
                    "text": result["text"],
                    "metadata": result.get("metadata", {}),
                    "fused_score": 0.0,
                    "retrieval_methods": [],
                    "vector_distance": None,
                    "bm25_score": None,
                    "vector_rank": None,
                    "bm25_rank": None
                }

            item = fused_results[chunk_id]

            item["fused_score"] += 1.0 / (RRF_K + rank)

            item["bm25_score"] = result.get("score")

            item["bm25_rank"] = rank

            item["retrieval_methods"].append("bm25")

        # Sort by combined RRF score.
        ranked_results = sorted(
            fused_results.values(),
            key=lambda item: (
                -item["fused_score"],
                item["chunk_id"]
            )
        )

        return ranked_results[:top_k]

    # -----------------------------------------------------
    # HYBRID SEARCH
    # -----------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        candidate_k: int = DEFAULT_CANDIDATE_K
    ) -> list[dict]:
        """
        Execute Vector Search and BM25 Search,
        then combine their results using RRF.
        """

        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if candidate_k <= 0:
            raise ValueError("candidate_k must be greater than zero.")

        if not self.is_initialized:
            raise RuntimeError(
                "Hybrid retriever is not initialized. "
                "Call build_index() first."
            )

        logger.info("Starting hybrid search: %s", query)

        # Retrieve more candidates than the final result count.
        retrieval_k = max(top_k, candidate_k)

        # 1. Vector retrieval.
        vector_results = search_similar_chunks(
            query=query,
            top_k=retrieval_k
        )

        # 2. BM25 retrieval.
        bm25_results = self.bm25_retriever.search(
            query=query,
            top_k=retrieval_k
        )

        logger.info(
            "Vector results: %s | BM25 results: %s",
            len(vector_results),
            len(bm25_results)
        )

        # 3. Merge using Reciprocal Rank Fusion.
        hybrid_results = self.reciprocal_rank_fusion(
            vector_results=vector_results,
            bm25_results=bm25_results,
            top_k=top_k
        )

        logger.info(
            "Hybrid search completed. Final results: %s",
            len(hybrid_results)
        )

        return hybrid_results


# ---------------------------------------------------------
# BASIC TEST
# ---------------------------------------------------------

if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s:%(name)s:%(message)s"
    )

    print("\nLOADING DOCUMENT CHUNKS")
    print("=" * 60)

    chunks = create_chunks()

    print(f"Total chunks: {len(chunks)}")

    print("\nINITIALIZING HYBRID RETRIEVER")
    print("=" * 60)

    retriever = HybridRetriever()

    indexed_count = retriever.build_index(chunks)

    print(f"BM25 indexed chunks: {indexed_count}")

    print("\nTESTING HYBRID RETRIEVAL")
    print("=" * 60)

    test_queries = [
        "What is the price of Chocolate Fudge Cake CK-001?",
        "Which allergens are present in Chicken Patty?",
        "What ingredients are used in Milk Bread?",
        "Who approves a PKR 70000 purchase?"
    ]

    for query in test_queries:

        print("\n" + "=" * 70)

        print(f"QUERY: {query}")

        results = retriever.search(
            query=query,
            top_k=5,
            candidate_k=15
        )

        if not results:

            print("No relevant chunks found.")

            continue

        for index, result in enumerate(results, start=1):

            metadata = result["metadata"]

            print(f"\nRESULT {index}")
            print("-" * 70)

            print(f"Chunk ID: {result['chunk_id']}")

            print(
                f"RRF Score: "
                f"{result['fused_score']:.6f}"
            )

            print(
                f"Retrieval methods: "
                f"{', '.join(result['retrieval_methods'])}"
            )

            print(f"Vector rank: {result['vector_rank']}")

            print(f"BM25 rank: {result['bm25_rank']}")

            print(f"BM25 score: {result['bm25_score']}")

            print(f"Vector distance: {result['vector_distance']}")

            print(
                f"Document: "
                f"{metadata.get('document_name', 'Unknown')}"
            )

            print(
                f"Page: "
                f"{metadata.get('page_number', 'Unknown')}"
            )

            print(
                f"Section: "
                f"{metadata.get('section_path_text', 'Unknown')}"
            )

            print(f"Text: {result['text'][:500]}")

    print("\nHYBRID RETRIEVAL TEST COMPLETED")
