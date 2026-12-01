
import logging
import re
from pathlib import Path

import pymupdf

from app.rag.document_loader import (
    DOCUMENTS_DIR,
    load_pdf_documents,
)
from app.rag.heading_detector import (
    detect_page_heading_details,
)


logger = logging.getLogger(__name__)


NUMBERED_SECTION_PATTERN = re.compile(
    r"^(\d+(?:\.\d+)*)(?:[.)])?\s+"
)

RECIPE_SECTION_PATTERN = re.compile(
    r"^RCP-\d+\s+",
    re.IGNORECASE,
)


def clean_text(text: str) -> str:
    """
    Clean extracted PDF text without removing meaningful content.
    """

    if not text:
        return ""

    text = text.replace("\xa0", " ")
    text = text.replace("\u00ad", "")
    text = text.replace("\ufeff", "")

    cleaned_lines = []

    for line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", line)
        line = line.strip()

        if line:
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def extract_tables(
    pdf_path: Path,
    page_index: int,
) -> list[dict]:
    """
    Extract structured tables and preserve their PDF coordinates.

    Each table contains:
    - table_index
    - bbox
    - rows
    """

    extracted_tables = []

    try:
        with pymupdf.open(pdf_path) as pdf:

            page = pdf[page_index]

            if not hasattr(page, "find_tables"):
                logger.warning(
                    "Table extraction is not supported: %s",
                    pdf_path.name,
                )
                return []

            table_finder = page.find_tables()

            for table_index, table in enumerate(
                table_finder.tables,
                start=1,
            ):

                raw_rows = table.extract()
                rows = []

                for raw_row in raw_rows:

                    row = [
                        clean_text(str(cell))
                        if cell is not None
                        else ""
                        for cell in raw_row
                    ]

                    if any(row):
                        rows.append(row)

                if rows:
                    extracted_tables.append({
                        "table_index": table_index,
                        "bbox": list(table.bbox),
                        "rows": rows,
                    })

    except Exception:
        logger.exception(
            "Table extraction failed: %s, page %s",
            pdf_path.name,
            page_index + 1,
        )

    return extracted_tables


def table_to_text(table: dict) -> str:
    """
    Convert structured table rows into readable text.
    """

    lines = []

    for row in table["rows"]:

        line = " | ".join(
            cell.replace("|", "/")
            for cell in row
        )

        lines.append(line)

    return "\n".join(lines)


def classify_content(
    text: str,
    tables: list[dict],
) -> str:
    """
    Classify page content.
    """

    if tables and text:
        return "text_and_tables"

    if tables:
        return "tables"

    return "text"


def update_section_state(
    section_state: list[str],
    heading: str,
) -> list[str]:
    """
    Update hierarchical section state.

    Numbered headings use their numbering depth.
    Recipe headings become children of the current parent.
    """

    heading = re.sub(
        r"\s+",
        " ",
        heading,
    ).strip()

    if not heading:
        return section_state

    numbered_match = NUMBERED_SECTION_PATTERN.match(
        heading
    )

    if numbered_match:

        section_number = numbered_match.group(1)
        depth = len(section_number.split("."))

        updated_state = section_state[:depth - 1]
        updated_state.append(heading)

        return updated_state

    if RECIPE_SECTION_PATTERN.match(heading):

        updated_state = [
            section
            for section in section_state
            if not RECIPE_SECTION_PATTERN.match(section)
        ]

        updated_state.append(heading)

        return updated_state

    if section_state:
        return section_state[:-1] + [heading]

    return [heading]


def get_section_snapshot(
    heading_details: list[dict],
    initial_section_state: list[str],
    target_y: float,
) -> list[str]:
    """
    Find the section active immediately before a given Y-coordinate.

    The nearest preceding heading determines the section.
    """

    selected_section = initial_section_state.copy()

    for heading in heading_details:

        heading_y = heading["bbox"][1]

        if heading_y > target_y:
            break

        selected_section = heading["section_path"].copy()

    return selected_section


def process_documents(
    documents_dir: Path = DOCUMENTS_DIR,
) -> list[dict]:
    """
    Process all loaded PDF pages.

    Returns:
    - Clean page text
    - Retrieval-friendly text
    - Structured tables with coordinates
    - Heading details with coordinates
    - Section hierarchy
    - Document and page metadata
    """

    documents_dir = Path(documents_dir)

    loaded_pages = load_pdf_documents(documents_dir)

    processed_pages = []

    # Maintain a separate section hierarchy per document.
    current_sections = {}

    for loaded_page in loaded_pages:

        metadata = loaded_page["metadata"]

        document_name = metadata["document_name"]
        document_id = metadata["document_id"]
        page_number = metadata["page_number"]

        pdf_path = documents_dir / document_name
        page_index = page_number - 1

        if document_id not in current_sections:
            current_sections[document_id] = []

        # Preserve section state before processing this page.
        initial_section_state = current_sections[
            document_id
        ].copy()

        # Step 1: Clean page text.
        cleaned_content = clean_text(
            loaded_page["content"]
        )

        # Step 2: Detect headings with coordinates.
        with pymupdf.open(pdf_path) as pdf:

            page = pdf[page_index]

            heading_details = detect_page_heading_details(
                page
            )

        # Step 3: Build section snapshots in reading order.
        for heading in heading_details:

            current_sections[document_id] = (
                update_section_state(
                    current_sections[document_id],
                    heading["text"],
                )
            )

            heading["section_path"] = (
                current_sections[document_id].copy()
            )

            heading["section_path_text"] = (
                " > ".join(heading["section_path"])
                if heading["section_path"]
                else "Unknown Section"
            )

        # Final section active at the end of this page.
        section_path = current_sections[
            document_id
        ].copy()

        current_section = (
            section_path[-1]
            if section_path
            else "Unknown Section"
        )

        section_path_text = (
            " > ".join(section_path)
            if section_path
            else "Unknown Section"
        )

        # Step 4: Extract tables with bounding boxes.
        tables = extract_tables(
            pdf_path,
            page_index,
        )

        # Step 5: Match every table with its preceding heading.
        for table in tables:

            table_top = table["bbox"][1]

            table_section_path = get_section_snapshot(
                heading_details,
                initial_section_state,
                table_top,
            )

            table_section = (
                table_section_path[-1]
                if table_section_path
                else "Unknown Section"
            )

            table["section"] = table_section

            table["section_path"] = (
                table_section_path.copy()
            )

            table["section_path_text"] = (
                " > ".join(table_section_path)
                if table_section_path
                else "Unknown Section"
            )

        # Step 6: Convert tables to retrieval-friendly text.
        table_texts = [
            table_to_text(table)
            for table in tables
        ]

        retrieval_parts = []

        if section_path:
            retrieval_parts.append(
                f"Document section: {section_path_text}"
            )

        if cleaned_content:
            retrieval_parts.append(cleaned_content)

        if table_texts:
            retrieval_parts.append(
                "EXTRACTED TABLES:\n"
                + "\n\n".join(table_texts)
            )

        retrieval_text = "\n\n".join(
            retrieval_parts
        )

        # Step 7: Classify page content.
        content_type = classify_content(
            cleaned_content,
            tables,
        )

        # Step 8: Build final processed page.
        processed_page = {
            "content": cleaned_content,
            "retrieval_text": retrieval_text,
            "headings": [
                heading["text"]
                for heading in heading_details
            ],
            "heading_details": heading_details,
            "tables": tables,
            "metadata": {
                **metadata,
                "section": current_section,
                "section_path": section_path,
                "section_path_text": section_path_text,
                "content_type": content_type,
                "table_count": len(tables),
                "character_count": len(cleaned_content),
            },
        }

        processed_pages.append(processed_page)

    logger.info(
        "Document processing completed. Processed pages: %s",
        len(processed_pages),
    )

    return processed_pages


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
    )

    pages = process_documents()

    total_tables = sum(
        len(page["tables"])
        for page in pages
    )

    print("\nDOCUMENT PROCESSING REPORT")
    print("=" * 70)

    print(f"Processed pages: {len(pages)}")
    print(f"Extracted tables: {total_tables}")

    for page in pages:

        metadata = page["metadata"]

        print("\nDocument:", metadata["document_name"])
        print("Document ID:", metadata["document_id"])
        print("Page:", metadata["page_number"])
        print("Page section:", metadata["section_path_text"])
        print("Content type:", metadata["content_type"])
        print("Characters:", metadata["character_count"])
        print("Tables:", metadata["table_count"])

        if page["heading_details"]:

            print("\nDetected heading details:")

            for heading in page["heading_details"]:

                print(
                    f"  {heading['text']} "
                    f"| Y: {heading['bbox'][1]:.2f} "
                    f"| Section: {heading['section_path_text']}"
                )

        if page["tables"]:

            print("\nExtracted table details:")

            for table in page["tables"]:

                print(
                    f"  Table {table['table_index']} "
                    f"| BBox: {table['bbox']} "
                    f"| Section: {table['section_path_text']}"
                )

                print(
                    "  First rows:",
                    table["rows"][:2],
                )

        print("-" * 70)

    print("\nDocument processing completed.")
