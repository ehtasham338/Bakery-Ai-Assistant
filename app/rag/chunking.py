
import hashlib
import logging
import re
from pathlib import Path

import pymupdf



import hashlib
import logging
import re
from pathlib import Path

import pymupdf


from app.rag.document_processor import process_documents

from app.rag.document_loader import DOCUMENTS_DIR



logger = logging.getLogger(__name__)

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 120

KEY_VALUE_LABELS = {
    "document code",
    "version",
    "effective date",
    "owner",
    "currency",
    "related documents",
}


def normalize_text(text: str) -> str:
    """Normalize whitespace while preserving meaningful text."""

    if not text:
        return ""

    text = text.replace("\xa0", " ")
    text = text.replace("\u00ad", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def create_chunk_id(
    document_id: str,
    page_number: int,
    chunk_type: str,
    content: str,
    table_index: int | None = None,
    row_index: int | None = None,
) -> str:
    """Generate a deterministic chunk ID."""

    identity = "|".join(
        [
            document_id,
            str(page_number),
            chunk_type,
            str(table_index or ""),
            str(row_index or ""),
            content,
        ]
    )

    digest = hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()[:20]

    return f"chunk-{digest}"


def split_long_paragraph(
    paragraph: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split long paragraphs at word boundaries, not character positions."""

    words = paragraph.split()

    if not words:
        return []

    chunks = []
    current_words = []
    current_length = 0

    for word in words:

        added_length = len(word) + (
            1 if current_words else 0
        )

        if current_words and current_length + added_length > chunk_size:

            chunks.append(" ".join(current_words))

            # Keep complete words as overlap.
            overlap_words = []
            overlap_length = 0

            for previous_word in reversed(current_words):

                word_length = len(previous_word) + 1

                if overlap_length + word_length > overlap:
                    break

                overlap_words.insert(0, previous_word)
                overlap_length += word_length

            current_words = overlap_words
            current_length = len(
                " ".join(current_words)
            )

        current_words.append(word)
        current_length += len(word) + (
            1 if len(current_words) > 1 else 0
        )

    if current_words:
        final_chunk = " ".join(current_words)

        if not chunks or final_chunk != chunks[-1]:
            chunks.append(final_chunk)

    return chunks


def split_text_into_chunks(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split text by paragraphs and sentences without broken fragments."""

    text = normalize_text(text)

    if not text:
        return []

    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]

    chunks = []
    current = ""

    for paragraph in paragraphs:

        if len(paragraph) > chunk_size:

            if current:
                chunks.append(current)
                current = ""

            chunks.extend(
                split_long_paragraph(
                    paragraph,
                    chunk_size,
                    overlap,
                )
            )
            continue

        candidate = (
            f"{current}\n\n{paragraph}"
            if current
            else paragraph
        )

        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)

            # Paragraphs are not cut in the middle.
            current = paragraph

    if current:
        chunks.append(current)

    return chunks


def _line_inside_table(
    line_bbox: tuple,
    table_bboxes: list,
) -> bool:
    """Check whether a PDF text line belongs to an extracted table."""

    line_rect = pymupdf.Rect(line_bbox)

    for table_bbox in table_bboxes:

        table_rect = pymupdf.Rect(table_bbox)

        intersection = line_rect & table_rect

        if intersection.is_empty:
            continue

        line_area = max(
            line_rect.get_area(),
            1,
        )

        overlap_ratio = (
            intersection.get_area() / line_area
        )

        if overlap_ratio >= 0.30:
            return True

    return False


def _get_initial_section(
    heading_details: list[dict],
    page_metadata: dict,
) -> list[str]:
    """Find the section active before the first heading on this page."""

    if heading_details:
        first_path = heading_details[0].get(
            "section_path",
            [],
        )

        return first_path[:-1]

    return page_metadata.get(
        "section_path",
        [],
    ).copy()


def extract_narrative_segments(page: dict) -> list[dict]:
    """
    Extract narrative text while excluding text inside table areas.

    Each returned segment contains its own section metadata.
    """

    metadata = page["metadata"]

    pdf_path = Path(
        metadata.get(
            "file_path",
            DOCUMENTS_DIR / metadata["document_name"],
        )
    )

    if not pdf_path.exists():
        pdf_path = DOCUMENTS_DIR / metadata["document_name"]

    page_index = metadata["page_number"] - 1

    tables = page.get("tables", [])

    table_bboxes = [
        table["bbox"]
        for table in tables
        if table.get("bbox")
    ]

    heading_details = sorted(
        page.get("heading_details", []),
        key=lambda item: item["bbox"][1],
    )

    segments = []

    try:
        with pymupdf.open(pdf_path) as pdf:

            pdf_page = pdf[page_index]

            page_dict = pdf_page.get_text(
                "dict",
                sort=True,
            )

            initial_section = _get_initial_section(
                heading_details,
                metadata,
            )

            active_section = initial_section.copy()
            heading_index = 0

            current_lines = []

            for block in page_dict["blocks"]:

                if block.get("type") != 0:
                    continue

                for line in block.get("lines", []):

                    line_bbox = line["bbox"]
                    line_y = line_bbox[1]

                    # Update section according to PDF reading position.
                    while (
                        heading_index < len(heading_details)
                        and heading_details[heading_index]["bbox"][1]
                        <= line_y
                    ):

                        active_section = heading_details[
                            heading_index
                        ].get(
                            "section_path",
                            active_section,
                        ).copy()

                        heading_index += 1

                    # Do not copy table text into narrative chunks.
                    if _line_inside_table(
                        line_bbox,
                        table_bboxes,
                    ):
                        continue

                    line_text = "".join(
                        span.get("text", "")
                        for span in line.get("spans", [])
                    )

                    line_text = normalize_text(line_text)

                    if not line_text:
                        continue

                    section_path = active_section.copy()

                    section_path_text = (
                        " > ".join(section_path)
                        if section_path
                        else "Unknown Section"
                    )

                    # Start a new segment when the section changes.
                    if (
                        current_lines
                        and segments[-1]["section_path"] != section_path
                    ):

                        segments[-1]["text"] = normalize_text(
                            "\n".join(current_lines)
                        )

                        current_lines = []

                    if not current_lines:
                        segments.append(
                            {
                                "text": "",
                                "section_path": section_path,
                                "section_path_text": section_path_text,
                            }
                        )

                    current_lines.append(line_text)

            if current_lines:
                segments[-1]["text"] = normalize_text(
                    "\n".join(current_lines)
                )

    except Exception:
        logger.exception(
            "Narrative extraction failed for %s page %s",
            metadata["document_name"],
            metadata["page_number"],
        )

        # Do not silently put table text back into narrative chunks.
        return []

    return [
        segment
        for segment in segments
        if segment["text"]
    ]


def build_metadata(
    page: dict,
    chunk_type: str,
    section_path: list[str] | None = None,
    table_index: int | None = None,
    row_index: int | None = None,
) -> dict:
    """Build metadata for an individual chunk."""

    page_metadata = page["metadata"]

    section_path = (
        section_path
        if section_path is not None
        else page_metadata.get("section_path", [])
    )

    return {
        "document_id": page_metadata["document_id"],
        "document_name": page_metadata["document_name"],
        "page_number": page_metadata["page_number"],
        "section": (
            section_path[-1]
            if section_path
            else "Unknown Section"
        ),
        "section_path": section_path.copy(),
        "section_path_text": (
            " > ".join(section_path)
            if section_path
            else "Unknown Section"
        ),
        "chunk_type": chunk_type,
        "source_type": page_metadata.get(
            "source_type",
            "pdf",
        ),
        "table_index": table_index,
        "row_index": row_index,
    }


def create_text_chunks(page: dict) -> list[dict]:
    """Create section-aware narrative chunks without table duplication."""

    chunks = []
    page_metadata = page["metadata"]

    segments = extract_narrative_segments(page)

    chunk_index = 0

    for segment in segments:

        text_parts = split_text_into_chunks(
            segment["text"]
        )

        for chunk_text in text_parts:

            chunk_index += 1

            metadata = build_metadata(
                page,
                chunk_type="narrative",
                section_path=segment["section_path"],
            )

            chunk_id = create_chunk_id(
                document_id=page_metadata["document_id"],
                page_number=page_metadata["page_number"],
                chunk_type=f"narrative-{chunk_index}",
                content=chunk_text,
            )

            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "text": chunk_text,
                    "metadata": {
                        **metadata,
                        "chunk_index": chunk_index,
                    },
                }
            )

    return chunks

def classify_table(section_path: str) -> str:
    """
    Classify a table according to its document section.
    """

    section = (section_path or "").lower()

    # FAQ tables
    if "faq" in section or "frequently asked questions" in section:
        return "faq"

    # Recipe tables
    if "recipe" in section or "rcp-" in section:
        return "recipe"

    # Default table classification
    return "table_row"


    
def is_key_value_table(rows: list[list[str]]) -> bool:
    """Identify two-column document metadata tables."""

    if not rows or len(rows[0]) != 2:
        return False

    first_cell = normalize_text(
        rows[0][0]
    ).lower().rstrip(":")

    return first_cell in KEY_VALUE_LABELS


def format_table_row(
    headers: list[str],
    row: list[str],
) -> list[str]:
    """Pair every table value with its corresponding column header."""

    pairs = []

    for index, cell in enumerate(row):

        value = normalize_text(cell)

        if not value:
            continue

        header = (
            headers[index]
            if index < len(headers)
            else f"Column {index + 1}"
        )

        pairs.append(
            f"{header}: {value}"
        )

    return pairs


def create_table_chunks(page: dict) -> list[dict]:
    """Create table, FAQ and recipe chunks with their own section metadata."""

    chunks = []
    page_metadata = page["metadata"]

    for table in page.get("tables", []):

        rows = table.get("rows", [])

        if not rows:
            continue

        table_index = table["table_index"]

        section_path = table.get(
            "section_path",
            [],
        )

        section_path_text = table.get(
            "section_path_text",
            "Unknown Section",
        )

        table_type = classify_table(
            section_path_text
        )

        key_value = is_key_value_table(rows)

        if key_value:
            headers = ["Field", "Value"]
            data_rows = rows
        else:
            headers = [
                normalize_text(cell)
                for cell in rows[0]
            ]

            headers = [
                header if header else f"Column {index + 1}"
                for index, header in enumerate(headers)
            ]

            data_rows = (
                rows[1:]
                if len(rows) > 1
                else rows
            )

        # Keep the full recipe table together.
        if table_type == "recipe":

            table_lines = []

            for row in data_rows:

                pairs = format_table_row(
                    headers,
                    row,
                )

                if pairs:
                    table_lines.append(
                        " | ".join(pairs)
                    )

            if not table_lines:
                continue

            chunk_text = (
                f"Document section: {section_path_text}\n"
                f"Table columns: {' | '.join(headers)}\n"
                f"Recipe details:\n"
                + "\n".join(table_lines)
            )

            metadata = build_metadata(
                page,
                chunk_type="recipe",
                section_path=section_path,
                table_index=table_index,
            )

            chunk_id = create_chunk_id(
                document_id=page_metadata["document_id"],
                page_number=page_metadata["page_number"],
                chunk_type="recipe",
                content=chunk_text,
                table_index=table_index,
            )

            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "text": chunk_text,
                    "metadata": metadata,
                }
            )

            continue

        # FAQ and normal tables: one complete row per chunk.
        for row_index, row in enumerate(
            data_rows,
            start=1,
        ):

            pairs = format_table_row(
                headers,
                row,
            )

            if not pairs:
                continue

            chunk_text = (
                f"Document section: {section_path_text}\n"
                f"Table columns: {' | '.join(headers)}\n"
                + "\n".join(pairs)
            )

            metadata = build_metadata(
                page,
                chunk_type=table_type,
                section_path=section_path,
                table_index=table_index,
                row_index=row_index,
            )

            chunk_id = create_chunk_id(
                document_id=page_metadata["document_id"],
                page_number=page_metadata["page_number"],
                chunk_type=table_type,
                content=chunk_text,
                table_index=table_index,
                row_index=row_index,
            )

            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "text": chunk_text,
                    "metadata": metadata,
                }
            )

    return chunks


def create_chunks(
    pages: list[dict] | None = None,
) -> list[dict]:
    """Convert processed PDF pages into retrieval-ready chunks."""

    if pages is None:
        pages = process_documents()

    all_chunks = []

    for page in pages:

        all_chunks.extend(
            create_text_chunks(page)
        )

        all_chunks.extend(
            create_table_chunks(page)
        )

    logger.info(
        "Chunking completed. Total chunks: %s",
        len(all_chunks),
    )

    return all_chunks


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
    )

    chunks = create_chunks()

    print("\nCHUNKING V2 REPORT")
    print("=" * 70)

    print("Total chunks:", len(chunks))

    chunk_types = {}

    for chunk in chunks:

        chunk_type = chunk["metadata"]["chunk_type"]

        chunk_types[chunk_type] = (
            chunk_types.get(chunk_type, 0) + 1
        )

    print("\nChunk types:")

    for chunk_type, count in sorted(chunk_types.items()):
        print(f"  {chunk_type}: {count}")

    print("\nSAMPLE CHUNKS")
    print("=" * 70)

    for chunk in chunks[:10]:

        metadata = chunk["metadata"]

        print("\nChunk ID:", chunk["chunk_id"])
        print("Type:", metadata["chunk_type"])
        print("Document:", metadata["document_name"])
        print("Page:", metadata["page_number"])
        print("Section:", metadata["section_path_text"])
        print("Table index:", metadata["table_index"])
        print("Row index:", metadata["row_index"])
        print("Text:")
        print(chunk["text"][:700])
        print("-" * 70)
