
import json
import logging
from pathlib import Path
from typing import Any

import chromadb

from app.rag.document_loader import PROJECT_ROOT
from app.rag.embeddings import embed_documents, embed_query


logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# CHROMA DB CONFIGURATION
# ---------------------------------------------------------

CHROMA_DB_DIR = PROJECT_ROOT / "data" / "chroma_db"

COLLECTION_NAME = "bakery_knowledge"

DEFAULT_TOP_K = 5

DEFAULT_BATCH_SIZE = 64


# ---------------------------------------------------------
# CHROMA CLIENT AND COLLECTION
# ---------------------------------------------------------

_chroma_client = None
_chroma_collection = None


def get_chroma_client():
    """
    Create and return a persistent ChromaDB client.

    PersistentClient automatically saves database data
    to the specified directory.
    """

    global _chroma_client

    if _chroma_client is None:

        CHROMA_DB_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        logger.info(
            "Initializing ChromaDB at: %s",
            CHROMA_DB_DIR
        )

        _chroma_client = chromadb.PersistentClient(
            path=str(CHROMA_DB_DIR)
        )

    return _chroma_client


def get_collection():
    """
    Get or create the bakery knowledge collection.

    Cosine distance is used for semantic similarity.
    """

    global _chroma_collection

    if _chroma_collection is None:

        client = get_chroma_client()

        _chroma_collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={
                "description": (
                    "Bakery product catalog, recipes, "
                    "allergen information and business policies"
                ),
                "hnsw:space": "cosine"
            }
        )

        logger.info(
            "ChromaDB collection ready: %s",
            COLLECTION_NAME
        )

    return _chroma_collection


# ---------------------------------------------------------
# CHUNK DATA HELPERS
# ---------------------------------------------------------

def get_chunk_text(chunk: dict) -> str:
    """
    Extract searchable text from a chunk.

    Supports common chunk text field names.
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
    Extract a stable ID from a chunk.
    """

    chunk_id = (
        chunk.get("chunk_id")
        or chunk.get("id")
    )

    if not chunk_id:

        raise ValueError(
            "Chunk must contain chunk_id or id."
        )

    return str(chunk_id)


def serialize_metadata_value(value: Any):
    """
    Convert metadata values into ChromaDB-supported types.

    ChromaDB metadata supports strings, integers,
    floats and booleans. Lists and dictionaries are
    serialized as JSON strings.
    """

    if value is None:
        return None

    if isinstance(value, (str, int, float, bool)):
        return value

    if isinstance(value, (list, dict)):
        return json.dumps(
            value,
            ensure_ascii=False
        )

    return str(value)


def get_chunk_metadata(chunk: dict) -> dict:
    """
    Extract and normalize metadata from a chunk.

    Preserves nested metadata and useful top-level fields.
    """

    metadata = {}

    nested_metadata = chunk.get("metadata", {})

    if isinstance(nested_metadata, dict):
        metadata.update(nested_metadata)

    reserved_fields = {
        "text",
        "content",
        "chunk_text",
        "metadata"
    }

    for key, value in chunk.items():

        if key not in reserved_fields:
            metadata.setdefault(key, value)

    normalized_metadata = {}

    for key, value in metadata.items():

        if not isinstance(key, str) or not key.strip():
            continue

        serialized_value = serialize_metadata_value(value)

        if serialized_value is not None:
            normalized_metadata[key] = serialized_value

    return normalized_metadata


# ---------------------------------------------------------
# STORE DOCUMENT CHUNKS
# ---------------------------------------------------------

def store_chunks(
    chunks: list[dict],
    batch_size: int = DEFAULT_BATCH_SIZE
) -> int:
    """
    Generate embeddings and store chunks in ChromaDB.

    Uses upsert so running ingestion again updates
    existing chunk IDs instead of creating duplicates.

    Returns the number of processed chunks.
    """

    if not chunks:
        logger.warning("No chunks received for storage.")
        return 0

    if batch_size <= 0:
        raise ValueError("Batch size must be greater than zero.")

    collection = get_collection()

    total_stored = 0

    logger.info(
        "Starting vector storage. Total chunks: %s",
        len(chunks)
    )

    for start_index in range(0, len(chunks), batch_size):

        batch = chunks[start_index:start_index + batch_size]

        ids = [
            get_chunk_id(chunk)
            for chunk in batch
        ]

        documents = [
            get_chunk_text(chunk)
            for chunk in batch
        ]

        metadatas = [
            get_chunk_metadata(chunk)
            for chunk in batch
        ]

        logger.info(
            "Generating embeddings for batch %s",
            (start_index // batch_size) + 1
        )

        embeddings = embed_documents(documents)

        if len(embeddings) != len(batch):

            raise ValueError(
                "Embedding count does not match chunk count."
            )

        collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings
        )

        total_stored += len(batch)

        logger.info(
            "Stored batch successfully. Progress: %s/%s",
            total_stored,
            len(chunks)
        )

    logger.info(
        "Vector storage completed. Total processed: %s",
        total_stored
    )

    return total_stored


# ---------------------------------------------------------
# VECTOR SIMILARITY SEARCH
# ---------------------------------------------------------

def search_similar_chunks(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    where: dict | None = None
) -> list[dict]:
    """
    Search ChromaDB using semantic similarity.

    1. Convert user query into an embedding.
    2. Search the ChromaDB collection.
    3. Return relevant chunks with metadata and distance.
    """

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    collection = get_collection()

    if collection.count() == 0:

        logger.warning(
            "ChromaDB collection is empty. "
            "Store document chunks first."
        )

        return []

    query_embedding = embed_query(query)

    search_arguments = {
        "query_embeddings": [query_embedding],
        "n_results": min(top_k, collection.count()),
        "include": [
            "documents",
            "metadatas",
            "distances"
        ]
    }

    if where is not None:
        search_arguments["where"] = where

    results = collection.query(**search_arguments)

    retrieved_chunks = []

    ids = results.get("ids", [[]])[0]
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for index in range(len(ids)):

        retrieved_chunks.append({
            "chunk_id": ids[index],
            "text": documents[index],
            "metadata": metadatas[index] or {},
            "distance": distances[index]
        })

    logger.info(
        "Retrieved %s chunks for query: %s",
        len(retrieved_chunks),
        query
    )

    return retrieved_chunks


# ---------------------------------------------------------
# COLLECTION INFORMATION
# ---------------------------------------------------------

def get_collection_count() -> int:
    """
    Return total number of stored chunks.
    """

    collection = get_collection()

    return collection.count()


# ---------------------------------------------------------
# BASIC TEST
# ---------------------------------------------------------

if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s:%(name)s:%(message)s"
    )

    from app.rag.chunking import create_chunks

    print("\nPROCESSING DOCUMENTS")
    print("=" * 60)

    chunks = create_chunks()

    print(f"Generated chunks: {len(chunks)}")

    print("\nSTORING CHUNKS IN CHROMADB")
    print("=" * 60)

    stored_count = store_chunks(chunks)

    print(f"Processed chunks: {stored_count}")

    print("\nCOLLECTION INFORMATION")
    print("=" * 60)

    total_count = get_collection_count()

    print(f"Total chunks in ChromaDB: {total_count}")

    print("\nTESTING SEMANTIC SEARCH")
    print("=" * 60)

    test_query = "What is the price of Chocolate Fudge Cake?"

    print(f"Query: {test_query}")

    search_results = search_similar_chunks(
        query=test_query,
        top_k=5
    )

    for index, result in enumerate(search_results, start=1):

        print(f"\nRESULT {index}")
        print("-" * 60)

        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Distance: {result['distance']}")
        print(f"Metadata: {result['metadata']}")
        print(f"Text: {result['text'][:500]}")

    print("\nVECTOR STORE TEST COMPLETED")
