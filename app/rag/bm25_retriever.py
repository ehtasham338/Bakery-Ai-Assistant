
import logging
import re
from typing import Any

from rank_bm25 import BM25Okapi

from app.rag.chunking import create_chunks


logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

DEFAULT_TOP_K = 5

TOKEN_PATTERN = re.compile(
    r"[a-z0-9]+(?:[-'][a-z0-9]+)*",
    re.IGNORECASE
)


# ---------------------------------------------------------
# TEXT TOKENIZATION
# ---------------------------------------------------------

def tokenize_text(text: str) -> list[str]:
    """
    Normalize and tokenize text for BM25.

    Preserves product codes such as CK-001 and BR-001.
    """

    if not isinstance(text, str):
        return []

    text = text.lower()

    tokens = TOKEN_PATTERN.findall(text)

    return tokens


# ---------------------------------------------------------
# CHUNK HELPERS
# ---------------------------------------------------------

def get_chunk_text(chunk: dict) -> str:
    """
    Extract text from a chunk.
    """

    text = (
        chunk.get("text")
        or chunk.get("content")
        or chunk.get("chunk_text")
    )

    if not isinstance(text, str) or not text.strip():

        raise ValueError(
            "Chunk must contain non-empty text, content "
            "or chunk_text."
        )

    return text.strip()


def get_chunk_id(chunk: dict) -> str:
    """
    Extract a stable chunk ID.
    """

    chunk_id = (
        chunk.get("chunk_id")
        or chunk.get("id")
    )

    if not chunk_id:

        metadata = chunk.get("metadata", {})

        if isinstance(metadata, dict):
            chunk_id = metadata.get("chunk_id")

    if not chunk_id:

        raise ValueError(
            "Chunk must contain chunk_id or id."
        )

    return str(chunk_id)


def get_chunk_metadata(chunk: dict) -> dict:
    """
    Extract chunk metadata.

    Supports nested metadata and top-level fields.
    """

    metadata = chunk.get("metadata", {})

    if not isinstance(metadata, dict):
        metadata = {}

    result = dict(metadata)

    reserved_fields = {
        "text",
        "content",
        "chunk_text",
        "metadata"
    }

    for key, value in chunk.items():

        if key not in reserved_fields:
            result.setdefault(key, value)

    return result


# ---------------------------------------------------------
# BM25 RETRIEVER
# ---------------------------------------------------------

class BM25Retriever:
    """
    Keyword-based retrieval using BM25Okapi.

    The index is maintained in memory.
    """

    def __init__(self):

        self.bm25 = None

        self.chunks = []

        self.tokenized_corpus = []

        logger.info("BM25Retriever initialized.")

    def build_index(self, chunks: list[dict]) -> int:
        """
        Build a BM25 index from document chunks.

        Each chunk becomes one searchable document.
        """

        if not chunks:

            raise ValueError(
                "Cannot build BM25 index: chunks are empty."
            )

        tokenized_corpus = []

        valid_chunks = []

        seen_ids = set()

        for chunk in chunks:

            chunk_id = get_chunk_id(chunk)

            if chunk_id in seen_ids:

                raise ValueError(
                    f"Duplicate chunk ID found: {chunk_id}"
                )

            seen_ids.add(chunk_id)

            text = get_chunk_text(chunk)

            tokens = tokenize_text(text)

            if not tokens:

                logger.warning(
                    "Skipping chunk with no searchable tokens: %s",
                    chunk_id
                )

                continue

            valid_chunks.append(chunk)

            tokenized_corpus.append(tokens)

        if not valid_chunks:

            raise ValueError(
                "No valid searchable chunks found."
            )

        self.bm25 = BM25Okapi(tokenized_corpus)

        self.chunks = valid_chunks

        self.tokenized_corpus = tokenized_corpus

        logger.info(
            "BM25 index built successfully. Indexed chunks: %s",
            len(self.chunks)
        )

        return len(self.chunks)

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K
    ) -> list[dict]:
        """
        Retrieve relevant chunks using BM25 scores.
        """

        if not query or not query.strip():

            raise ValueError(
                "Search query cannot be empty."
            )

        if top_k <= 0:

            raise ValueError(
                "top_k must be greater than zero."
            )

        if self.bm25 is None:

            raise RuntimeError(
                "BM25 index has not been built. "
                "Call build_index() first."
            )

        query_tokens = tokenize_text(query)

        if not query_tokens:

            return []

        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: (-float(scores[index]), index)
        )

        results = []

        for index in ranked_indices:

            score = float(scores[index])

            # Do not return chunks with zero or negative relevance.
            if score <= 0:
                continue

            chunk = self.chunks[index]

            results.append({
                "chunk_id": get_chunk_id(chunk),
                "text": get_chunk_text(chunk),
                "metadata": get_chunk_metadata(chunk),
                "score": score,
                "retrieval_method": "bm25"
            })

            if len(results) >= top_k:
                break

        logger.info(
            "BM25 retrieved %s chunks for query: %s",
            len(results),
            query
        )

        return results

    def get_index_size(self) -> int:
        """
        Return the number of indexed chunks.
        """

        return len(self.chunks)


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

    print(f"Total chunks generated: {len(chunks)}")

    print("\nBUILDING BM25 INDEX")
    print("=" * 60)

    retriever = BM25Retriever()

    indexed_count = retriever.build_index(chunks)

    print(f"Indexed chunks: {indexed_count}")

    print("\nTESTING BM25 SEARCH")
    print("=" * 60)

    test_queries = [
        "What is the price of Chocolate Fudge Cake CK-001?",
        "Which allergens are present in Chicken Patty?",
        "What ingredients are used in Milk Bread?",
        "Who approves a PKR 70000 purchase?"
    ]

    for query in test_queries:

        print("\n" + "=" * 60)

        print(f"QUERY: {query}")

        results = retriever.search(
            query=query,
            top_k=5
        )

        if not results:

            print("No matching chunks found.")

            continue

        for index, result in enumerate(results, start=1):

            metadata = result["metadata"]

            print(f"\nRESULT {index}")
            print("-" * 60)

            print(f"Chunk ID: {result['chunk_id']}")

            print(f"BM25 Score: {result['score']:.4f}")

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

    print("\nBM25 RETRIEVER TEST COMPLETED")
