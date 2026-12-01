
"""
Context Builder for Bakery AI RAG System.

Responsibilities:
1. Accept reranked retrieval records.
2. Prioritize complete recipe tables.
3. Remove redundant recipe ingredient rows.
4. Remove exact duplicate records.
5. Preserve document and page metadata.
6. Format retrieved information into LLM-ready context.
7. Track source references for future citations.
8. Enforce context size and record limits.
"""

from __future__ import annotations

import logging
import re
from typing import Any


logger = logging.getLogger(__name__)


class ContextBuilder:
    """
    Converts reranked retrieval records into clean,
    structured, LLM-ready context.
    """

    def __init__(
        self,
        max_context_chars: int = 18000,
        max_records: int = 10,
    ) -> None:

        if max_context_chars <= 0:
            raise ValueError("max_context_chars must be greater than zero.")

        if max_records <= 0:
            raise ValueError("max_records must be greater than zero.")

        self.max_context_chars = max_context_chars
        self.max_records = max_records

    # ---------------------------------------------------------
    # 1. TEXT NORMALIZATION
    # ---------------------------------------------------------

    @staticmethod
    def _normalize_text(value: Any) -> str:
        """
        Normalizes text for duplicate detection.
        """

        if value is None:
            return ""

        text = str(value).casefold()
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[^\w\s]", "", text)

        return text.strip()

    # ---------------------------------------------------------
    # 2. SAFE VALUE EXTRACTION
    # ---------------------------------------------------------

    @staticmethod
    def _get_value(
        record: dict[str, Any],
        key: str,
        default: Any = None,
    ) -> Any:
        """
        Safely extracts a value from a retrieval record.
        """

        value = record.get(key, default)

        return default if value is None else value

    # ---------------------------------------------------------
    # 3. RECIPE NAME NORMALIZATION
    # ---------------------------------------------------------

    def _normalize_recipe_name(self, record: dict[str, Any]) -> str:
        """
        Extracts normalized recipe name.
        """

        recipe_name = self._get_value(record, "recipe_name")

        if recipe_name:
            return self._normalize_text(recipe_name)

        return ""

    # ---------------------------------------------------------
    # 4. RECIPE TABLE PRIORITIZATION
    # ---------------------------------------------------------

    def _remove_redundant_recipe_rows(
        self,
        records: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        When a complete recipe table exists, individual
        ingredient rows for the same recipe are redundant.

        The complete recipe table is retained.
        """

        complete_recipe_names = set()

        for record in records:

            if record.get("record_type") == "recipe_table":

                recipe_name = self._normalize_recipe_name(record)

                if recipe_name:
                    complete_recipe_names.add(recipe_name)

        filtered_records = []

        for record in records:

            record_type = record.get("record_type")

            recipe_name = self._normalize_recipe_name(record)

            if (
                record_type == "table_row"
                and record.get("context_type") == "recipe_ingredients"
                and recipe_name
                and recipe_name in complete_recipe_names
            ):

                logger.debug(
                    "Removed redundant recipe row: %s",
                    recipe_name,
                )

                continue

            filtered_records.append(record)

        return filtered_records

    # ---------------------------------------------------------
    # 5. EXACT DUPLICATE REMOVAL
    # ---------------------------------------------------------

    def _remove_duplicate_records(
        self,
        records: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Removes exact duplicate records.

        Different pages or different source records are
        preserved even if their text happens to be similar.
        """

        seen = set()
        unique_records = []

        for record in records:

            record_id = record.get("record_id")

            if record_id:

                duplicate_key = (
                    "record_id",
                    str(record_id),
                )

            else:

                duplicate_key = (
                    str(record.get("document_id", "")),
                    str(record.get("page_number", "")),
                    str(record.get("record_type", "")),
                    self._normalize_text(record.get("text", "")),
                )

            if duplicate_key in seen:
                continue

            seen.add(duplicate_key)
            unique_records.append(record)

        return unique_records

    # ---------------------------------------------------------
    # 6. SOURCE METADATA
    # ---------------------------------------------------------

    @staticmethod
    def _build_source_metadata(
        record: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Extracts source information for citations.
        """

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
            "rerank_score": record.get("rerank_score"),
        }

    # ---------------------------------------------------------
    # 7. SOURCE FORMATTING
    # ---------------------------------------------------------

    @staticmethod
    def _format_source(
        record: dict[str, Any],
    ) -> str:
        """
        Creates a human-readable source label.
        """

        document_name = (
            record.get("document_name")
            or record.get("document_id")
            or "Unknown document"
        )

        page_number = record.get("page_number")

        source = f"Document: {document_name}"

        if page_number is not None:
            source += f" | Page: {page_number}"

        section_path = record.get("section_path")

        if section_path:
            if isinstance(section_path, (list, tuple)):
                section_path = " > ".join(
                    str(part) for part in section_path
                )

            source += f" | Section: {section_path}"

        table_index = record.get("table_index")

        if table_index is not None:
            source += f" | Table: {table_index}"

        row_index = record.get("row_index")

        if row_index is not None:
            source += f" | Row: {row_index}"

        return source

    # ---------------------------------------------------------
    # 8. RECORD FORMATTING
    # ---------------------------------------------------------

    def _format_record(
        self,
        record: dict[str, Any],
        source_number: int,
    ) -> str:
        """
        Formats one retrieval record for the LLM.
        """

        record_type = record.get("record_type", "document")
        context_type = record.get("context_type", "general")

        content = str(record.get("text") or "").strip()

        if not content:
            return ""

        source = self._format_source(record)

        recipe_name = record.get("recipe_name")

        lines = [
            f"[SOURCE {source_number}]",
            f"Record Type: {record_type}",
            f"Context Type: {context_type}",
        ]

        if recipe_name:
            lines.append(f"Recipe: {recipe_name}")

        lines.extend(
            [
                f"Source Information: {source}",
                "Content:",
                content,
            ]
        )

        return "\n".join(lines)

    # ---------------------------------------------------------
    # 9. MAIN CONTEXT BUILDING METHOD
    # ---------------------------------------------------------

    def build(
        self,
        records: list[dict[str, Any]],
        query: str = "",
    ) -> dict[str, Any]:
        """
        Builds final LLM-ready context.

        Args:
            records:
                Reranked retrieval records.

            query:
                Original user query.

        Returns:
            Dictionary containing:
                - query
                - context
                - sources
                - records_used
                - records_received
                - context_characters
        """

        if not isinstance(records, list):
            raise TypeError("records must be a list.")

        if not records:
            logger.warning("No retrieval records received.")

            return {
                "query": query,
                "context": "",
                "sources": [],
                "records_used": 0,
                "records_received": 0,
                "context_characters": 0,
            }

        # Keep only dictionary records containing usable text.
        valid_records = [
            record
            for record in records
            if (
                isinstance(record, dict)
                and str(record.get("text") or "").strip()
            )
        ]

        # Step 1: Prioritize complete recipe information.
        filtered_records = self._remove_redundant_recipe_rows(
            valid_records
        )

        # Step 2: Remove exact duplicate records.
        unique_records = self._remove_duplicate_records(
            filtered_records
        )

        # Step 3: Apply maximum record limit.
        selected_records = unique_records[:self.max_records]

        # Step 4: Format records and enforce context length.
        context_parts = []
        sources = []
        current_length = 0

        for record in selected_records:

            source_number = len(sources) + 1

            formatted_record = self._format_record(
                record,
                source_number,
            )

            if not formatted_record:
                continue

            separator = "\n\n"
            additional_length = len(separator) + len(formatted_record)

            if current_length + additional_length > self.max_context_chars:

                remaining_space = (
                    self.max_context_chars - current_length
                )

                if remaining_space > len(separator) + 100:

                    available_content = (
                        remaining_space - len(separator)
                    )

                    truncated_record = formatted_record[
                        :available_content
                    ]

                    context_parts.append(
                        separator + truncated_record
                    )

                    sources.append(
                        self._build_source_metadata(record)
                    )

                logger.warning(
                    "Context character limit reached. "
                    "Remaining records were skipped."
                )

                break

            context_parts.append(separator + formatted_record)

            sources.append(
                self._build_source_metadata(record)
            )

            current_length += additional_length

        context = "".join(context_parts).strip()

        result = {
            "query": query,
            "context": context,
            "sources": sources,
            "records_used": len(sources),
            "records_received": len(records),
            "context_characters": len(context),
        }

        logger.info(
            "Context built successfully | "
            "Received: %s | Used: %s | Characters: %s",
            len(records),
            len(sources),
            len(context),
        )

        return result
