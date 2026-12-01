
import logging
import math
from typing import Any, Optional

from sentence_transformers import CrossEncoder


logger = logging.getLogger("bakery_ai.reranker")


class CrossEncoderReranker:
    """
    Cross-Encoder based document reranker.

    Responsibilities:
    1. Load a Cross-Encoder model.
    2. Accept documents returned by existing retrievers.
    3. Compare each document with the user query.
    4. Calculate relevance scores.
    5. Sort documents by relevance.
    6. Return the top relevant documents.

    This component does not perform document retrieval.
    It only reranks already retrieved documents.
    """

    DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        batch_size: int = 16,
        max_length: int = 512,
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = device

        self.model: Optional[CrossEncoder] = None

        logger.info(
            "CrossEncoderReranker initialized. Model: %s",
            self.model_name,
        )

    def load_model(self) -> None:
        """
        Load the Cross-Encoder model only once.

        Subsequent calls reuse the already loaded model.
        """

        if self.model is not None:
            logger.info("Cross-Encoder model already loaded.")
            return

        logger.info(
            "Loading Cross-Encoder model: %s",
            self.model_name,
        )

        model_kwargs = {
            "max_length": self.max_length,
        }

        if self.device:
            model_kwargs["device"] = self.device

        self.model = CrossEncoder(
            self.model_name,
            **model_kwargs,
        )

        logger.info("Cross-Encoder model loaded successfully.")

    @staticmethod
    def _get_value(
        record: Any,
        key: str,
        default: Any = None,
    ) -> Any:
        """
        Read a value from a dictionary or object.
        """

        if isinstance(record, dict):
            return record.get(key, default)

        return getattr(record, key, default)

    @classmethod
    def _extract_text(cls, record: Any) -> str:
        """
        Extract searchable text from common retriever result formats.

        Supports:
        - Dictionary records
        - String documents
        - Document-like objects
        - Nested metadata
        - Table rows
        """

        if isinstance(record, str):
            return record.strip()

        text_fields = [
            "searchable_text",
            "retrieval_text",
            "page_content",
            "chunk_text",
            "document_text",
            "content",
            "text",
        ]

        for field in text_fields:
            value = cls._get_value(record, field)

            if isinstance(value, str) and value.strip():
                return value.strip()

        # Some retrievers keep content inside metadata.
        metadata = cls._get_value(record, "metadata", {})

        if isinstance(metadata, dict):
            for field in text_fields:
                value = metadata.get(field)

                if isinstance(value, str) and value.strip():
                    return value.strip()

        # Support records containing table rows.
        rows = cls._get_value(record, "rows")

        if isinstance(rows, list):
            return cls._rows_to_text(rows)

        # Support nested document objects.
        document = cls._get_value(record, "document")

        if document is not None and document is not record:
            return cls._extract_text(document)

        return ""

    @staticmethod
    def _rows_to_text(rows: list) -> str:
        """
        Convert table rows into readable text.
        """

        formatted_rows = []

        for row in rows:
            if isinstance(row, dict):
                formatted_rows.append(
                    " | ".join(
                        f"{key}: {value}"
                        for key, value in row.items()
                    )
                )

            elif isinstance(row, (list, tuple)):
                formatted_rows.append(
                    " | ".join(str(value) for value in row)
                )

            else:
                formatted_rows.append(str(row))

        return "\n".join(formatted_rows)

    @staticmethod
    def _normalize_record(record: Any) -> dict:
        """
        Convert different record types into dictionaries.

        Original metadata and document information are preserved
        wherever available.
        """

        if isinstance(record, dict):
            return record.copy()

        if isinstance(record, str):
            return {"content": record}

        if hasattr(record, "model_dump"):
            return record.model_dump()

        if hasattr(record, "__dict__"):
            return vars(record).copy()

        return {"content": str(record)}

    @staticmethod
    def _normalize_scores(scores: Any) -> list[float]:
        """
        Convert model output into a list of Python floats.
        """

        if hasattr(scores, "tolist"):
            scores = scores.tolist()

        if isinstance(scores, (int, float)):
            return [float(scores)]

        return [float(score) for score in scores]

    @staticmethod
    def _sigmoid(score: float) -> float:
        """
        Convert a raw model score into a 0-1 display value.

        This is not a calibrated probability.
        """

        if score >= 0:
            return 1.0 / (1.0 + math.exp(-score))

        exp_score = math.exp(score)

        return exp_score / (1.0 + exp_score)

    def rerank(
        self,
        query: str,
        documents: list,
        top_k: Optional[int] = 5,
        min_score: Optional[float] = None,
    ) -> list[dict]:
        """
        Rerank retrieved documents against a user query.

        Args:
            query:
                Original user question.

            documents:
                Documents returned by an existing retriever.

            top_k:
                Maximum number of results to return.
                None means return all ranked results.

            min_score:
                Optional minimum raw Cross-Encoder score.

        Returns:
            Ranked dictionaries containing original document
            information and reranking scores.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if not documents:
            logger.warning("No documents received for reranking.")
            return []

        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be greater than zero or None.")

        self.load_model()

        normalized_documents = []
        model_inputs = []

        for index, document in enumerate(documents):

            document_text = self._extract_text(document)

            if not document_text:
                logger.warning(
                    "Skipping document at index %s: no searchable text.",
                    index,
                )
                continue

            normalized_document = self._normalize_record(document)

            normalized_documents.append(normalized_document)

            model_inputs.append(
                [query.strip(), document_text]
            )

        if not model_inputs:
            logger.warning("No valid document text found.")
            return []

        logger.info(
            "Reranking %s documents for query: %s",
            len(model_inputs),
            query,
        )

        raw_scores = self.model.predict(
            model_inputs,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        scores = self._normalize_scores(raw_scores)

        if len(scores) != len(normalized_documents):
            raise RuntimeError(
                "Model returned an unexpected number of scores."
            )

        ranked_results = []

        for document, score in zip(normalized_documents, scores):

            if min_score is not None and score < min_score:
                continue

            result = document.copy()

            # Preserve original document information.
            # Add reranker-specific metadata.
            result["rerank_score"] = score
            result["rerank_score_0_1"] = self._sigmoid(score)

            ranked_results.append(result)

        # Highest relevance score comes first.
        ranked_results.sort(
            key=lambda item: item["rerank_score"],
            reverse=True,
        )

        # Assign final ranking positions.
        for rank, result in enumerate(ranked_results, start=1):
            result["rerank_rank"] = rank

        if top_k is not None:
            ranked_results = ranked_results[:top_k]

        logger.info(
            "Reranking completed. Returned %s documents.",
            len(ranked_results),
        )

        return ranked_results


def main():
    """
    Standalone smoke test using bakery-related example documents.

    These are illustrative records, not live PDF retrieval results.
    """

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s:%(name)s:%(message)s",
    )

    query = "What are the ingredients of Chocolate Fudge Cake?"

    documents = [
        {
            "content": (
                "Milk Bread recipe. "
                "Flour 4000g, Milk 1800ml, Sugar 320g."
            ),
            "document_id": "DOC-CAT-002",
            "page_number": 4,
            "record_type": "recipe_table",
        },
        {
            "content": (
                "Chocolate Fudge Cake recipe. "
                "Flour 300g, Sugar 350g, Cocoa powder 90g, "
                "Baking powder 8g, Eggs 4 large, Milk 250ml, "
                "Vegetable oil 120ml, Hot coffee or water 200ml, "
                "Ganache dark chocolate 300g, "
                "Ganache fresh cream 300ml."
            ),
            "document_id": "DOC-CAT-002",
            "page_number": 4,
            "record_type": "recipe_table",
        },
        {
            "content": (
                "Chocolate Fudge Cake price is PKR 1,650 "
                "for a 1 lb product."
            ),
            "document_id": "DOC-CAT-002",
            "page_number": 2,
            "record_type": "table_row",
        },
        {
            "content": (
                "Chicken Patty ingredients include chicken, "
                "flour and seasoning."
            ),
            "document_id": "DOC-CAT-002",
            "page_number": 3,
            "record_type": "table_row",
        },
        {
            "content": (
                "Bakery purchase approval policy. "
                "Purchases above PKR 50,000 require "
                "Owner/Admin approval."
            ),
            "document_id": "DOC-POL-003",
            "page_number": 7,
            "record_type": "table_row",
        },
    ]

    reranker = CrossEncoderReranker()

    results = reranker.rerank(
        query=query,
        documents=documents,
        top_k=5,
    )

    print("\n" + "=" * 75)
    print("BAKERY RERANKER RESULTS")
    print("=" * 75)

    print(f"\nQUERY: {query}\n")

    for result in results:
        print("-" * 75)
        print(f"RANK: {result['rerank_rank']}")
        print(f"RAW SCORE: {result['rerank_score']:.4f}")
        print(
            "DISPLAY SCORE: "
            f"{result['rerank_score_0_1']:.4f}"
        )
        print(f"DOCUMENT ID: {result.get('document_id')}")
        print(f"PAGE: {result.get('page_number')}")
        print(f"TYPE: {result.get('record_type')}")
        print(f"CONTENT: {result.get('content')}")

    print("\n" + "=" * 75)
    print("RERANKER TEST COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
