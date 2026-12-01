
import logging
import re

from app.rag.chunking import create_chunks
from app.rag.document_processor import process_documents


logger = logging.getLogger(__name__)


REQUIRED_METADATA = {
    "document_id",
    "document_name",
    "page_number",
    "section",
    "section_path",
    "section_path_text",
    "chunk_type",
    "source_type",
    "table_index",
    "row_index",
}


def normalize_for_comparison(text: str) -> str:
    """Normalize text for reliable duplicate comparison."""

    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)

    return " ".join(text.split())


def validate_unique_chunk_ids(chunks: list[dict]) -> list[str]:
    """Find duplicate chunk IDs."""

    errors = []

    chunk_ids = [
        chunk.get("chunk_id")
        for chunk in chunks
    ]

    seen = set()

    for chunk_id in chunk_ids:

        if not chunk_id:
            errors.append("A chunk has a missing chunk_id.")
            continue

        if chunk_id in seen:
            errors.append(
                f"Duplicate chunk ID: {chunk_id}"
            )

        seen.add(chunk_id)

    return errors


def validate_non_empty_chunks(chunks: list[dict]) -> list[str]:
    """Ensure every chunk contains meaningful text."""

    errors = []

    for index, chunk in enumerate(chunks):

        text = chunk.get("text", "")

        if not isinstance(text, str) or not text.strip():
            errors.append(
                f"Chunk at index {index} has empty text."
            )

    return errors


def validate_metadata(chunks: list[dict]) -> list[str]:
    """Check required metadata fields."""

    errors = []

    for index, chunk in enumerate(chunks):

        metadata = chunk.get("metadata")

        if not isinstance(metadata, dict):
            errors.append(
                f"Chunk at index {index} has invalid metadata."
            )
            continue

        missing_fields = (
            REQUIRED_METADATA - metadata.keys()
        )

        if missing_fields:
            errors.append(
                f"Chunk {chunk.get('chunk_id')} "
                f"is missing metadata: {sorted(missing_fields)}"
            )

        if not metadata.get("document_id"):
            errors.append(
                f"Chunk {chunk.get('chunk_id')} has empty document_id."
            )

        if not metadata.get("document_name"):
            errors.append(
                f"Chunk {chunk.get('chunk_id')} has empty document_name."
            )

        if not isinstance(metadata.get("page_number"), int):
            errors.append(
                f"Chunk {chunk.get('chunk_id')} has invalid page_number."
            )

    return errors


def validate_faq_chunks(chunks: list[dict]) -> list[str]:
    """Ensure FAQ questions and answers stay together."""

    errors = []

    faq_chunks = [
        chunk
        for chunk in chunks
        if chunk.get("metadata", {}).get("chunk_type") == "faq"
    ]

    for chunk in faq_chunks:

        text = chunk.get("text", "")

        if "Question:" not in text:
            errors.append(
                f"FAQ chunk {chunk.get('chunk_id')} "
                "does not contain Question."
            )

        if "Answer:" not in text:
            errors.append(
                f"FAQ chunk {chunk.get('chunk_id')} "
                "does not contain Answer."
            )

    if not faq_chunks:
        errors.append("No FAQ chunks were generated.")

    return errors


def validate_recipe_chunks(chunks: list[dict]) -> list[str]:
    """Ensure recipe chunks contain their expected structure."""

    errors = []

    recipe_chunks = [
        chunk
        for chunk in chunks
        if chunk.get("metadata", {}).get("chunk_type") == "recipe"
    ]

    for chunk in recipe_chunks:

        text = chunk.get("text", "")

        if "Recipe details:" not in text:
            errors.append(
                f"Recipe chunk {chunk.get('chunk_id')} "
                "is missing Recipe details."
            )

        if "Table columns:" not in text:
            errors.append(
                f"Recipe chunk {chunk.get('chunk_id')} "
                "is missing table headers."
            )

    if not recipe_chunks:
        errors.append("No recipe chunks were generated.")

    return errors


def validate_table_headers(chunks: list[dict]) -> list[str]:
    """Ensure table-based chunks preserve their column headers."""

    errors = []

    table_types = {
        "table_row",
        "faq",
        "recipe",
    }

    for chunk in chunks:

        metadata = chunk.get("metadata", {})

        if metadata.get("chunk_type") not in table_types:
            continue

        text = chunk.get("text", "")

        if "Table columns:" not in text:
            errors.append(
                f"Table chunk {chunk.get('chunk_id')} "
                "is missing Table columns."
            )

    return errors


def validate_narrative_table_separation(
    pages: list[dict],
    chunks: list[dict],
) -> list[str]:
    """
    Detect substantial table cell text duplicated
    inside narrative chunks on the same PDF page.
    """

    errors = []

    narrative_by_page = {}

    for chunk in chunks:

        metadata = chunk.get("metadata", {})

        if metadata.get("chunk_type") != "narrative":
            continue

        key = (
            metadata.get("document_id"),
            metadata.get("page_number"),
        )

        narrative_by_page.setdefault(key, []).append(
            normalize_for_comparison(
                chunk.get("text", "")
            )
        )

    for page in pages:

        page_metadata = page.get("metadata", {})

        key = (
            page_metadata.get("document_id"),
            page_metadata.get("page_number"),
        )

        narrative_text = " ".join(
            narrative_by_page.get(key, [])
        )

        if not narrative_text:
            continue

        for table in page.get("tables", []):

            for row_index, row in enumerate(
                table.get("rows", []),
                start=1,
            ):

                for cell in row:

                    normalized_cell = (
                        normalize_for_comparison(cell)
                    )

                    # Ignore short values such as Yes, No,
                    # Active, or small numeric values.
                    if len(normalized_cell) < 35:
                        continue

                    if normalized_cell in narrative_text:

                        errors.append(
                            f"Possible table duplication: "
                            f"{page_metadata.get('document_name')} "
                            f"| Page {page_metadata.get('page_number')} "
                            f"| Table {table.get('table_index')} "
                            f"| Row {row_index} "
                            f"| Cell: {cell[:80]}"
                        )

    return errors


def validate_chunks(
    pages: list[dict],
    chunks: list[dict],
) -> dict:
    """Run all chunking validation checks."""

    checks = [
        ("Unique chunk IDs", validate_unique_chunk_ids(chunks)),
        ("Non-empty chunks", validate_non_empty_chunks(chunks)),
        ("Required metadata", validate_metadata(chunks)),
        ("FAQ question and answer", validate_faq_chunks(chunks)),
        ("Recipe structure", validate_recipe_chunks(chunks)),
        ("Table headers", validate_table_headers(chunks)),
        (
            "Narrative/table separation",
            validate_narrative_table_separation(
                pages,
                chunks,
            ),
        ),
    ]

    total_errors = 0

    print("\nCHUNKING VALIDATION REPORT")
    print("=" * 65)

    for check_name, errors in checks:

        if errors:
            print(f"\nFAILED: {check_name}")

            for error in errors:
                print(" -", error)

            total_errors += len(errors)

        else:
            print(f"PASSED: {check_name}")

    chunk_types = {}

    for chunk in chunks:

        chunk_type = chunk.get(
            "metadata",
            {},
        ).get(
            "chunk_type",
            "unknown",
        )

        chunk_types[chunk_type] = (
            chunk_types.get(chunk_type, 0) + 1
        )

    print("\nCHUNK SUMMARY")
    print("-" * 65)
    print("Total chunks:", len(chunks))

    for chunk_type, count in sorted(chunk_types.items()):
        print(f"{chunk_type}: {count}")

    print("\nTOTAL VALIDATION ERRORS:", total_errors)

    if total_errors == 0:
        print("\nALL VALIDATION CHECKS PASSED.")

    else:
        print("\nVALIDATION NEEDS ATTENTION.")

    return {
        "total_chunks": len(chunks),
        "total_errors": total_errors,
        "checks": checks,
    }


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
    )

    print("Processing PDF documents...")

    pages = process_documents()

    print("\nGenerating chunks...")

    chunks = create_chunks(pages)

    validate_chunks(
        pages,
        chunks,
    )
