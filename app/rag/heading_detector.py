
import re
import statistics

import pymupdf


# Repeated document headers that should never become section headings.
HEADER_PATTERN = re.compile(
    r"^(SWEET CRUMBS BAKERY|DOC-(CAT|POL)-\d+)\b",
    re.IGNORECASE,
)

# Numbered headings:
# 2. Product Catalog
# 2.1 Cake sizes
# 8.3 Access rules
NUMBERED_HEADING_PATTERN = re.compile(
    r"^\d+(?:\.\d+)*[.)]?\s+\S+"
)

# Recipe headings:
# RCP-001 Milk Bread (BR-001)
RECIPE_HEADING_PATTERN = re.compile(
    r"^RCP-\d+\s+\S+",
    re.IGNORECASE,
)

BULLET_PATTERN = re.compile(
    r"^(?:[•●▪◦‣*-])\s+"
)

INSTRUCTION_VERBS = {
    "add", "apply", "attach", "bake", "brush", "check",
    "choose", "click", "cool", "divide", "enter", "fill",
    "heat", "knead", "mix", "move", "open", "place",
    "print", "record", "select", "sift", "stir", "use",
}

IGNORED_LABELS = {
    "contents",
    "table of contents",
    "page",
    "document information",
}


def _inside_table(x: float, y: float, table_boxes: list) -> bool:
    """
    Check whether a text line's center point is inside a table.
    """

    for bbox in table_boxes:
        x0, y0, x1, y1 = bbox

        if x0 <= x <= x1 and y0 <= y <= y1:
            return True

    return False


def _is_instruction(text: str) -> bool:
    """
    Identify numbered recipe or administrative instructions.
    """

    match = re.match(r"^\d+[.)]\s+(.+)", text)

    if not match:
        return False

    instruction_text = match.group(1).strip().lower()
    words = instruction_text.split()

    if not words:
        return False

    first_word = words[0].strip(".,:;")

    if first_word in INSTRUCTION_VERBS:
        return True

    if text.rstrip().endswith((".", "!", "?")):
        return True

    return False


def _is_valid_heading_text(text: str) -> bool:
    """
    Validate heading text before checking its visual formatting.
    """

    normalized = re.sub(r"\s+", " ", text).strip()

    if len(normalized) < 3 or len(normalized) > 100:
        return False

    if normalized.lower() in IGNORED_LABELS:
        return False

    if HEADER_PATTERN.match(normalized):
        return False

    if BULLET_PATTERN.match(normalized):
        return False

    if normalized.endswith((".", "!", "?")):
        return False

    if _is_instruction(normalized):
        return False

    if re.match(
        r"^\d+(?:\.\d+)?\s*(lb|kg|g|ml|oz)\b",
        normalized,
        re.IGNORECASE,
    ):
        return False

    if len(normalized.split()) > 14:
        return False

    return True


def detect_page_heading_details(
    page: pymupdf.Page,
) -> list[dict]:
    """
    Detect headings and preserve their PDF coordinates.

    Each heading contains:
    - text
    - bbox
    - y_position
    - font_size
    - is_bold
    - heading_type

    bbox format:
    [x0, y0, x1, y1]

    Coordinates are in PDF page coordinate space.
    """

    page_data = page.get_text("dict")

    # Ignore a first page containing a table of contents.
    if page.number == 0:
        first_page_text = page.get_text("text")

        if re.search(
            r"\bContents\b|\bTable of Contents\b",
            first_page_text,
            re.IGNORECASE,
        ):
            return []

    lines = []
    font_sizes = []
    table_boxes = []

    # Detect table boundaries.
    if hasattr(page, "find_tables"):
        try:
            table_finder = page.find_tables()

            table_boxes = [
                table.bbox
                for table in table_finder.tables
            ]

        except Exception:
            table_boxes = []

    # Extract text and visual formatting.
    for block in page_data.get("blocks", []):

        if block.get("type") != 0:
            continue

        for line in block.get("lines", []):

            spans = line.get("spans", [])

            text = " ".join(
                span.get("text", "").strip()
                for span in spans
                if span.get("text", "").strip()
            ).strip()

            if not text:
                continue

            sizes = [
                span.get("size", 0)
                for span in spans
                if span.get("text", "").strip()
            ]

            if not sizes:
                continue

            max_size = max(sizes)
            font_sizes.extend(sizes)

            is_bold = any(
                (span.get("flags", 0) & 16)
                or "bold" in span.get("font", "").lower()
                for span in spans
            )

            bbox = line.get("bbox", [0, 0, 0, 0])

            lines.append({
                "text": text,
                "font_size": max_size,
                "is_bold": is_bold,
                "x": (bbox[0] + bbox[2]) / 2,
                "y": (bbox[1] + bbox[3]) / 2,
                "y_top": bbox[1],
                "y_bottom": bbox[3],
                "bbox": list(bbox),
            })

    if not lines or not font_sizes:
        return []

    body_font_size = statistics.median(font_sizes)

    detected_headings = []
    seen_headings = set()

    for line in lines:

        normalized = re.sub(
            r"\s+",
            " ",
            line["text"],
        ).strip()

        if not _is_valid_heading_text(normalized):
            continue

        # Ignore page headers and footers.
        if (
            line["y_top"] < 35
            or line["y_bottom"] > page.rect.height - 30
        ):
            continue

        # Ignore text inside detected tables.
        if _inside_table(
            line["x"],
            line["y"],
            table_boxes,
        ):
            continue

        is_numbered_heading = bool(
            NUMBERED_HEADING_PATTERN.match(normalized)
        )

        is_recipe_heading = bool(
            RECIPE_HEADING_PATTERN.match(normalized)
        )

        if is_numbered_heading:
            heading_type = "numbered"

        elif is_recipe_heading:
            heading_type = "recipe"

        else:
            larger_font = (
                line["font_size"] >= body_font_size + 1.5
            )

            bold_font = line["is_bold"]

            if not (
                larger_font
                or (
                    bold_font
                    and len(normalized.split()) <= 10
                )
            ):
                continue

            heading_type = "formatted"

        # Avoid duplicate heading entries.
        duplicate_key = (
            normalized.lower(),
            round(line["y"], 1),
        )

        if duplicate_key in seen_headings:
            continue

        seen_headings.add(duplicate_key)

        detected_headings.append({
            "text": normalized,
            "bbox": line["bbox"],
            "y_position": line["y"],
            "font_size": line["font_size"],
            "is_bold": line["is_bold"],
            "heading_type": heading_type,
        })

    # Maintain PDF reading order.
    detected_headings.sort(
        key=lambda heading: (
            heading["bbox"][1],
            heading["bbox"][0],
        )
    )

    return detected_headings


def detect_page_headings(
    page: pymupdf.Page,
) -> list[str]:
    """
    Backward-compatible function.

    Existing code that expects list[str] can continue
    using this function.
    """

    heading_details = detect_page_heading_details(page)

    return [
        heading["text"]
        for heading in heading_details
    ]
