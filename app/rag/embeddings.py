
import logging
import os

import numpy as np
from sentence_transformers import SentenceTransformer


logger = logging.getLogger(__name__)

# Default embedding model.
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Model can be changed later through .env.
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    DEFAULT_EMBEDDING_MODEL,
)

# Process documents in batches to control memory usage.
DEFAULT_BATCH_SIZE = 32

# all-MiniLM-L6-v2 produces 384-dimensional vectors.
EXPECTED_EMBEDDING_DIMENSION = 384

# Reuse one model instance instead of loading it repeatedly.
_embedding_model = None


def get_embedding_model() -> SentenceTransformer:
    """
    Load the embedding model once and reuse it.

    The model is downloaded automatically on the first run
    if it is not already available in the local cache.
    """

    global _embedding_model

    if _embedding_model is None:

        logger.info(
            "Loading embedding model: %s",
            EMBEDDING_MODEL_NAME,
        )

        _embedding_model = SentenceTransformer(
            EMBEDDING_MODEL_NAME
        )

        dimension = (
            _embedding_model.get_sentence_embedding_dimension()
        )

        if dimension != EXPECTED_EMBEDDING_DIMENSION:
            raise ValueError(
                f"Unexpected embedding dimension: {dimension}. "
                f"Expected: {EXPECTED_EMBEDDING_DIMENSION}"
            )

        logger.info(
            "Embedding model loaded successfully. Dimension: %s",
            dimension,
        )

    return _embedding_model


def get_embedding_dimension() -> int:
    """Return the embedding model's output dimension."""

    model = get_embedding_model()

    dimension = model.get_sentence_embedding_dimension()

    if dimension is None:
        raise RuntimeError(
            "Could not determine embedding dimension."
        )

    return int(dimension)


def _validate_texts(texts: list[str]) -> None:
    """Validate input texts before generating embeddings."""

    if not isinstance(texts, list):
        raise TypeError(
            "Input must be a list of strings."
        )

    for index, text in enumerate(texts):

        if not isinstance(text, str):
            raise TypeError(
                f"Text at index {index} must be a string."
            )

        if not text.strip():
            raise ValueError(
                f"Text at index {index} is empty."
            )


def embed_documents(
    texts: list[str],
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[list[float]]:
    """
    Generate normalized embeddings for multiple document chunks.

    Returns:
        A list containing one 384-dimensional vector per input text.
    """

    _validate_texts(texts)

    if not texts:
        return []

    if batch_size <= 0:
        raise ValueError(
            "batch_size must be greater than zero."
        )

    model = get_embedding_model()

    logger.info(
        "Generating document embeddings. Total texts: %s",
        len(texts),
    )

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    expected_shape = (
        len(texts),
        EXPECTED_EMBEDDING_DIMENSION,
    )

    if embeddings.shape != expected_shape:
        raise RuntimeError(
            f"Unexpected embedding shape: {embeddings.shape}. "
            f"Expected: {expected_shape}"
        )

    logger.info(
        "Document embeddings generated successfully. Shape: %s",
        embeddings.shape,
    )

    return embeddings.tolist()


def embed_query(text: str) -> list[float]:
    """
    Generate an embedding for a single user query.

    Uses the same model and normalization settings as document
    embeddings so both vectors can be compared consistently.
    """

    if not isinstance(text, str):
        raise TypeError(
            "Query must be a string."
        )

    if not text.strip():
        raise ValueError(
            "Query cannot be empty."
        )

    model = get_embedding_model()

    embedding = model.encode(
        text,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    embedding = np.asarray(
        embedding,
        dtype=np.float32,
    )

    if embedding.shape != (
        EXPECTED_EMBEDDING_DIMENSION,
    ):
        raise RuntimeError(
            f"Unexpected query embedding shape: {embedding.shape}"
        )

    return embedding.tolist()


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s:%(name)s:%(message)s",
    )

    # Import here to avoid unnecessary module-level dependencies.
    from app.rag.chunking import create_chunks

    print("\nLOADING VALIDATED CHUNKS")
    print("=" * 60)

    chunks = create_chunks()

    print("Total chunks:", len(chunks))

    # Extract chunk text while preserving the original order.
    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    print("\nGENERATING DOCUMENT EMBEDDINGS")
    print("=" * 60)

    document_embeddings = embed_documents(texts)

    print("Total vectors:", len(document_embeddings))
    print(
        "Vector dimensions:",
        len(document_embeddings[0]) if document_embeddings else 0,
    )

    print("\nTESTING QUERY EMBEDDING")
    print("=" * 60)

    query = "What is the price of Chocolate Fudge Cake?"

    query_embedding = embed_query(query)

    print("Query:", query)
    print("Query vector dimensions:", len(query_embedding))

    print("\nEMBEDDING VALIDATION")
    print("=" * 60)

    print(
        "Document vectors match chunks:",
        len(document_embeddings) == len(chunks),
    )

    print(
        "Document vector dimensions correct:",
        all(
            len(vector) == EXPECTED_EMBEDDING_DIMENSION
            for vector in document_embeddings
        ),
    )

    print(
        "Query vector dimensions correct:",
        len(query_embedding) == EXPECTED_EMBEDDING_DIMENSION,
    )

    print(
        "First vector sample:",
        document_embeddings[0][:5] if document_embeddings else [],
    )

    print("\nEMBEDDING TEST COMPLETED.")
