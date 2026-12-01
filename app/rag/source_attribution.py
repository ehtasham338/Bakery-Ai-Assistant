
"""
Source Attribution for Bakery AI RAG System.

Responsibilities:
1. Extract source metadata from retrieved records.
2. Generate unique source references.
3. Link context records to their original PDF sources.
4. Build structured citations.
5. Attach citations to generated answers.
6. Format citations for chatbot responses.
7. Avoid duplicate source references.
8. Preserve document, page, section and table metadata.
"""

from __future__ import annotations

import logging
import re
from typing import Any


logger = logging.getLogger(__name__)


class SourceAttribution:
    """
    Manages source references and citations for RAG answers.
    """

    def __init__(self) -> None:
        self._source_registry: dict[str, dict[str, Any]] = {}

    # ---------------------------------------------------------
    # 1. NORMALIZE SOURCE VALUES
    # ---------------------------------------------------------

    @staticmethod
    def _normalize(value: Any) -> str:
        """
        Normalizes values for consistent source identification.
        """

        if value is None:
            return ""

        return re.sub(
            r"\s+",
            " ",
            str(value).strip(),
        )

    # ---------------------------------------------------------
    # 2. EXTRACT SOURCE METADATA
    # ---------------------------------------------------------

    def extract_source(
        self,
        record: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Extracts source metadata from a retrieval record
        or Context Builder source record.
        """

        if not isinstance(record, dict):
            raise TypeError("Source record must be a dictionary.")

        return {
            "record_id": record.get("record_id"),
            "document_id": record.get("document_id"),
            "document_name": record.get("document_name"),
            "page_number": record.get("page_number"),
            "section_path": record.get("section_path"),
            "record_type": record.get("record_type"),
            "context_type": record.get("context_type"),
            "table_index": record.get("table_index"),
            "row_index": record.get("row_index"),
            "recipe_name": record.get("recipe_name"),
        }

    # ---------------------------------------------------------
    # 3. GENERATE UNIQUE SOURCE ID
    # ---------------------------------------------------------

    def _generate_source_id(
        self,
        source: dict[str, Any],
    ) -> str:
        """
        Generates a stable reference ID for a document page.
        """

        document_id = self._normalize(
            source.get("document_id")
        )

        document_name = self._normalize(
            source.get("document_name")
        )

        page_number = self._normalize(
            source.get("page_number")
        )

        identity = document_id or document_name

        if not identity:
            identity = "UNKNOWN_DOCUMENT"

        normalized_identity = re.sub(
            r"[^A-Za-z0-9]+",
            "_",
            identity,
        ).strip("_").upper()

        return f"SRC-{normalized_identity}-P{page_number or 'NA'}"

    # ---------------------------------------------------------
    # 4. REGISTER SOURCE
    # ---------------------------------------------------------

    def register_source(
        self,
        record: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Registers a source and returns its reference.
        """

        source = self.extract_source(record)

        source_id = self._generate_source_id(source)

        if source_id not in self._source_registry:

            self._source_registry[source_id] = {
                "source_id": source_id,
                **source,
            }

            logger.debug(
                "Source registered: %s",
                source_id,
            )

        return self._source_registry[source_id].copy()

    # ---------------------------------------------------------
    # 5. REGISTER MULTIPLE SOURCES
    # ---------------------------------------------------------

    def register_sources(
        self,
        records: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Registers multiple source records.

        Duplicate document-page references are merged
        into one source entry.
        """

        if not isinstance(records, list):
            raise TypeError("records must be a list.")

        registered = []
        seen = set()

        for record in records:

            if not isinstance(record, dict):
                continue

            source = self.register_source(record)

            source_id = source["source_id"]

            if source_id in seen:
                continue

            seen.add(source_id)
            registered.append(source)

        return registered

    # ---------------------------------------------------------
    # 6. REGISTER CONTEXT BUILDER OUTPUT
    # ---------------------------------------------------------

    def register_context(
        self,
        context_result: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """
        Registers sources from Context Builder output.

        Expected structure:
        {
            "context": "...",
            "sources": [...]
        }
        """

        if not isinstance(context_result, dict):
            raise TypeError("context_result must be a dictionary.")

        records = context_result.get("sources", [])

        if not isinstance(records, list):
            raise TypeError("context sources must be a list.")

        return self.register_sources(records)

    # ---------------------------------------------------------
    # 7. GET SOURCE BY ID
    # ---------------------------------------------------------

    def get_source(
        self,
        source_id: str,
    ) -> dict[str, Any] | None:
        """
        Retrieves one registered source.
        """

        source = self._source_registry.get(source_id)

        return source.copy() if source else None

    # ---------------------------------------------------------
    # 8. GET ALL SOURCES
    # ---------------------------------------------------------

    def get_all_sources(self) -> list[dict[str, Any]]:
        """
        Returns all currently registered sources.
        """

        return [
            source.copy()
            for source in self._source_registry.values()
        ]

    # ---------------------------------------------------------
    # 9. BUILD CITATION
    # ---------------------------------------------------------

    def build_citation(
        self,
        source_id: str,
    ) -> dict[str, Any] | None:
        """
        Builds a user-facing citation from a source ID.
        """

        source = self.get_source(source_id)

        if source is None:
            logger.warning(
                "Unknown source reference: %s",
                source_id,
            )
            return None

        document_name = (
            source.get("document_name")
            or source.get("document_id")
            or "Unknown document"
        )

        page_number = source.get("page_number")

        section_path = source.get("section_path")

        if isinstance(section_path, (list, tuple)):
            section_path = " > ".join(
                str(item) for item in section_path
            )

        return {
            "source_id": source_id,
            "document_name": document_name,
            "document_id": source.get("document_id"),
            "page_number": page_number,
            "section_path": section_path,
            "record_type": source.get("record_type"),
            "table_index": source.get("table_index"),
            "row_index": source.get("row_index"),
            "recipe_name": source.get("recipe_name"),
            "citation_text": self._format_citation_text(
                document_name=document_name,
                page_number=page_number,
                section_path=section_path,
            ),
        }

    # ---------------------------------------------------------
    # 10. FORMAT CITATION TEXT
    # ---------------------------------------------------------

    @staticmethod
    def _format_citation_text(
        document_name: str,
        page_number: Any = None,
        section_path: Any = None,
    ) -> str:
        """
        Formats a readable source citation.
        """

        parts = [str(document_name)]

        if page_number is not None:
            parts.append(f"Page {page_number}")

        if section_path:
            parts.append(f"Section: {section_path}")

        return " | ".join(parts)

    # ---------------------------------------------------------
    # 11. BUILD ALL CITATIONS
    # ---------------------------------------------------------

    def build_citations(
        self,
        source_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Builds citations for selected or all registered sources.
        """

        if source_ids is None:
            source_ids = list(self._source_registry.keys())

        citations = []
        seen = set()

        for source_id in source_ids:

            if source_id in seen:
                continue

            seen.add(source_id)

            citation = self.build_citation(source_id)

            if citation:
                citations.append(citation)

        return citations

    # ---------------------------------------------------------
    # 12. ATTACH CITATIONS TO ANSWER
    # ---------------------------------------------------------

    def attach_citations(
        self,
        answer: str,
        source_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """
        Attaches structured citations to an LLM-generated answer.

        Does not generate or verify the factual answer itself.
        """

        if not isinstance(answer, str):
            raise TypeError("answer must be a string.")

        citations = self.build_citations(source_ids)

        return {
            "answer": answer,
            "citations": citations,
            "has_sources": bool(citations),
        }

    # ---------------------------------------------------------
    # 13. FORMAT ANSWER WITH SOURCES
    # ---------------------------------------------------------

    def format_answer(
        self,
        answer: str,
        source_ids: list[str] | None = None,
    ) -> str:
        """
        Formats an answer with a readable Sources section.
        """

        result = self.attach_citations(
            answer=answer,
            source_ids=source_ids,
        )

        formatted_answer = result["answer"]

        citations = result["citations"]

        if not citations:
            return formatted_answer

        source_lines = ["\n\nSources:"]

        for index, citation in enumerate(
            citations,
            start=1,
        ):

            source_lines.append(
                f"[{index}] {citation['citation_text']}"
            )

        return formatted_answer + "\n" + "\n".join(source_lines)

    # ---------------------------------------------------------
    # 14. RESET SOURCE REGISTRY
    # ---------------------------------------------------------

    def clear(self) -> None:
        """
        Clears registered sources.

        Useful when starting a new request or conversation
        with a new source registry instance.
        """

        self._source_registry.clear()

        logger.debug("Source registry cleared.")
