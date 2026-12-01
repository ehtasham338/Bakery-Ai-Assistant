
import json
import logging
import re
from pathlib import Path
from typing import Any


logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TREE_PATH = PROJECT_ROOT / "data" / "document_tree.json"

TOKEN_PATTERN = re.compile(
    r"[a-z0-9]+(?:[-'][a-z0-9]+)*",
    re.IGNORECASE,
)

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "which",
    "who", "when", "where", "how", "much", "many", "does", "do",
    "can", "could", "should", "would", "of", "in", "on", "for",
    "to", "from", "and", "or", "with", "by", "me", "please",
}

INTENT_WORDS = {
    "price", "prices", "cost", "costs", "rate", "rates",
    "priced", "pricing", "current", "currently",
    "allergen", "allergens", "allergy", "allergies",
    "present", "contains", "contain", "containing",
    "ingredient", "ingredients", "recipe", "recipes",
}

ALLERGEN_TERMS = {
    "allergen", "allergens", "allergy", "allergies",
}

INGREDIENT_TERMS = {
    "ingredient", "ingredients", "recipe", "recipes",
}

PRICE_TERMS = {
    "price", "prices", "cost", "costs",
    "rate", "rates", "priced", "pricing",
}


def tokenize(text: str) -> list[str]:
    """Convert text into searchable lowercase tokens."""

    return [
        token.lower()
        for token in TOKEN_PATTERN.findall(text or "")
        if token.lower() not in STOP_WORDS
    ]


def calculate_relevance(
    query: str,
    searchable_text: str,
) -> float:
    """Calculate deterministic lexical relevance."""

    query_tokens = set(tokenize(query))
    document_tokens = set(tokenize(searchable_text))

    if not query_tokens or not document_tokens:
        return 0.0

    matched_tokens = query_tokens.intersection(document_tokens)

    coverage_score = len(matched_tokens) / len(query_tokens)

    phrase_bonus = (
        0.2
        if query.lower().strip() in searchable_text.lower()
        else 0.0
    )

    return coverage_score + phrase_bonus


class HierarchicalRetriever:
    """
    Search document pages, individual table rows,
    and complete recipe tables without embeddings.

    Supports:
    - Price retrieval
    - Allergen retrieval
    - Ingredient retrieval
    - General policy and document retrieval
    """

    def __init__(self, tree_path: Path = TREE_PATH):
        self.tree_path = Path(tree_path)
        self.tree: dict[str, Any] = {}

    # -------------------------------------------------
    # 1. LOAD DOCUMENT TREE
    # -------------------------------------------------

    def load_tree(self) -> None:
        """Load the generated document tree JSON."""

        if not self.tree_path.exists():
            raise FileNotFoundError(
                f"Document tree not found: {self.tree_path}. "
                "Run: uv run python -m app.rag.document_tree"
            )

        with self.tree_path.open("r", encoding="utf-8") as file:
            self.tree = json.load(file)

        logger.info("Document tree loaded successfully.")

    # -------------------------------------------------
    # 2. WALK DOCUMENT TREE
    # -------------------------------------------------

    def _walk_tree(
        self,
        node: dict[str, Any],
        document_id: str = "",
        document_name: str = "",
        section_path: list[str] | None = None,
        page_number: int | None = None,
    ):
        """Traverse the tree and preserve parent context."""

        if section_path is None:
            section_path = []

        node_type = node.get("type", "")
        metadata = node.get("metadata") or {}

        if node_type == "document":

            document_id = (
                metadata.get("document_id")
                or node.get("id", "")
            )

            document_name = (
                metadata.get("document_name")
                or node.get("name", "")
            )

        if node_type == "section":

            section_name = node.get("name", "")

            if section_name and (
                not section_path or section_path[-1] != section_name
            ):
                section_path = [*section_path, section_name]

        if node_type == "page":

            page_number = metadata.get("page_number")

            stored_path = metadata.get("section_path")

            if isinstance(stored_path, list) and stored_path:
                current_section_path = stored_path
            else:
                current_section_path = section_path

            section_path = current_section_path

            yield {
                "node": node,
                "node_type": "page",
                "document_id": (
                    metadata.get("document_id") or document_id
                ),
                "document_name": document_name,
                "page_number": page_number,
                "section_path": current_section_path,
                "metadata": metadata,
            }

        elif node_type == "table":

            yield {
                "node": node,
                "node_type": "table",
                "document_id": document_id,
                "document_name": document_name,
                "page_number": page_number,
                "section_path": section_path,
                "metadata": metadata,
            }

        for child in node.get("children", []):

            yield from self._walk_tree(
                child,
                document_id=document_id,
                document_name=document_name,
                section_path=section_path,
                page_number=page_number,
            )

    # -------------------------------------------------
    # 3. IDENTIFY RECIPE HEADINGS
    # -------------------------------------------------

    @staticmethod
    def _extract_recipe_headings(
        page_text: str,
    ) -> list[dict[str, str]]:
        """Extract recipe headings from page text."""

        recipes = []

        pattern = re.compile(
            r"\b(RCP-\d{3})\s+([^\r\n]+)",
            re.IGNORECASE,
        )

        for match in pattern.finditer(page_text or ""):

            recipe_code = match.group(1).upper()
            recipe_name = match.group(2).strip()

            recipe_name = re.sub(
                r"\s*\([A-Z]{2,}-\d+\)\s*$",
                "",
                recipe_name,
                flags=re.IGNORECASE,
            ).strip()

            if not recipe_name:
                continue

            recipes.append({
                "recipe_code": recipe_code,
                "recipe_name": recipe_name,
                "recipe_label": f"{recipe_code} {recipe_name}",
            })

        return recipes

    # -------------------------------------------------
    # 4. NORMALIZE TABLE ROWS
    # -------------------------------------------------

    @staticmethod
    def _normalize_rows(rows: Any) -> list[list[str]]:
        """Normalize extracted table rows."""

        if not isinstance(rows, list):
            return []

        normalized_rows = []

        for row in rows:

            if not isinstance(row, list):
                continue

            normalized_row = [
                str(cell).strip() if cell is not None else ""
                for cell in row
            ]

            if any(normalized_row):
                normalized_rows.append(normalized_row)

        return normalized_rows

    # -------------------------------------------------
    # 5. DETECT QUERY INTENT
    # -------------------------------------------------

    @staticmethod
    def _detect_query_intent(query: str) -> str:
        """
        Detect the user's question category.

        Supported intents:
        - price
        - allergen
        - ingredients
        - general
        """

        query_tokens = set(tokenize(query))

        if query_tokens.intersection(PRICE_TERMS):
            return "price"

        if query_tokens.intersection(ALLERGEN_TERMS):
            return "allergen"

        if query_tokens.intersection(INGREDIENT_TERMS):
            return "ingredients"

        if re.search(r"\bhow\s+much\b", query, re.IGNORECASE):
            return "price"

        return "general"

    # -------------------------------------------------
    # 6. EXTRACT PRODUCT / ENTITY WORDS
    # -------------------------------------------------

    @staticmethod
    def _extract_entity_tokens(
        query: str,
    ) -> set[str]:
        """
        Extract meaningful product/entity words from a query.

        Examples:
        'What is the price of Chocolate Fudge Cake?'
        -> chocolate, fudge, cake

        'Which allergens are present in Chicken Patty?'
        -> chicken, patty
        """

        return {
            token
            for token in tokenize(query)
            if token not in INTENT_WORDS
        }

    # -------------------------------------------------
    # 7. IDENTIFY ALLERGEN TABLES
    # -------------------------------------------------

    @staticmethod
    def _is_allergen_table(
        headers: list[str],
        section_path: list[str] | None = None,
    ) -> bool:
        """
        Identify an actual allergen matrix using its columns.

        Section names are deliberately NOT used because
        unrelated tables may inherit the same section path.
        """

        normalized_headers = {
            re.sub(r"\s+", " ", header.strip().lower())
            for header in headers
        }

        allergen_columns = {
            "gluten",
            "egg",
            "milk",
            "tree nuts",
            "soy",
            "sesame",
            "peanuts",
            "fish",
            "shellfish",
        }

        matching_columns = normalized_headers.intersection(
            allergen_columns
        )

        return (
            "product" in normalized_headers
            and len(matching_columns) >= 3
        )

    # -------------------------------------------------
    # 8. BUILD SEARCHABLE RECORDS
    # -------------------------------------------------

    def _build_searchable_records(self) -> list[dict[str, Any]]:
        """Build page records, table rows and complete recipe tables."""

        records = []

        key_value_labels = {
            "document code",
            "version",
            "effective date",
            "owner",
            "currency",
            "related documents",
        }

        items = list(self._walk_tree(self.tree))

        # -------------------------------------------------
        # Group tables by document and page.
        # -------------------------------------------------

        page_recipe_headings = {}
        page_tables = {}

        for item in items:

            page_key = (
                item["document_id"],
                item["page_number"],
            )

            if item["node_type"] == "page":

                page_text = (
                    item["metadata"].get("content")
                    or item["metadata"].get("retrieval_text")
                    or ""
                )

                page_recipe_headings[page_key] = (
                    self._extract_recipe_headings(page_text)
                )

            elif item["node_type"] == "table":

                page_tables.setdefault(page_key, []).append(item)

        # -------------------------------------------------
        # Associate recipe headings with ingredient tables.
        # -------------------------------------------------

        table_recipe_context = {}

        for page_key, tables in page_tables.items():

            recipes = page_recipe_headings.get(page_key, [])

            ingredient_tables = []

            for table_item in tables:

                rows = self._normalize_rows(
                    table_item["metadata"].get("rows", [])
                )

                if not rows:
                    continue

                headers = [
                    value.lower().strip()
                    for value in rows[0]
                ]

                is_ingredient_table = (
                    "ingredient" in headers
                    and "quantity" in headers
                )

                if is_ingredient_table:

                    bbox = table_item["metadata"].get("bbox") or []

                    try:
                        vertical_position = float(bbox[1])
                    except (IndexError, TypeError, ValueError):
                        vertical_position = float("inf")

                    ingredient_tables.append(
                        (vertical_position, table_item)
                    )

            ingredient_tables.sort(key=lambda item: item[0])

            for index, (_, table_item) in enumerate(ingredient_tables):

                if index < len(recipes):

                    table_recipe_context[
                        table_item["node"].get("id", "")
                    ] = recipes[index]

        # -------------------------------------------------
        # Build records.
        # -------------------------------------------------

        for item in items:

            node = item["node"]
            metadata = item["metadata"]

            document_name = item["document_name"]
            document_id = item["document_id"]
            page_number = item["page_number"]
            section_path = item["section_path"]

            section_text = " > ".join(section_path)
            section_lower = section_text.lower()

            # =============================================
            # A. PAGE RECORD
            # =============================================

            if item["node_type"] == "page":

                page_text = (
                    metadata.get("content")
                    or metadata.get("retrieval_text")
                    or ""
                )

                if (
                    not isinstance(page_text, str)
                    or not page_text.strip()
                ):
                    continue

                # A page is a page, not an allergen table.
                records.append({
                    "record_id": node.get("id", ""),
                    "record_type": "page",
                    "context_type": "page",
                    "document_id": document_id,
                    "document_name": document_name,
                    "page_number": page_number,
                    "section_path": section_path,
                    "text": page_text,
                    "searchable_text": (
                        f"{document_name} "
                        f"{section_text} "
                        f"{page_text}"
                    ),
                })

            # =============================================
            # B. TABLE RECORDS
            # =============================================

            elif item["node_type"] == "table":

                normalized_rows = self._normalize_rows(
                    metadata.get("rows", [])
                )

                if not normalized_rows:
                    continue

                first_cell = (
                    normalized_rows[0][0].strip().lower()
                    if normalized_rows[0]
                    else ""
                )

                is_key_value_table = (
                    first_cell in key_value_labels
                )

                if is_key_value_table:

                    headers = []
                    data_rows = normalized_rows
                    start_row_index = 0

                else:

                    headers = normalized_rows[0]
                    data_rows = normalized_rows[1:]
                    start_row_index = 1

                    if not any(header.strip() for header in headers):

                        headers = [
                            f"Column {index + 1}"
                            for index in range(
                                max(len(row) for row in normalized_rows)
                            )
                        ]

                        data_rows = normalized_rows
                        start_row_index = 0

                table_index = metadata.get("table_index")
                table_id = node.get("id", "")

                recipe = table_recipe_context.get(table_id)

                is_allergen = self._is_allergen_table(
                    headers,
                    section_path,
                )

                # -----------------------------------------
                # Determine table context.
                # -----------------------------------------

                if recipe:

                    context_type = "recipe_ingredients"

                    table_context = (
                        f"Recipe ingredients "
                        f"{recipe['recipe_label']} "
                        f"{recipe['recipe_name']}"
                    )

                    record_section_path = [
                        "Standard Recipes",
                        recipe["recipe_label"],
                    ]

                elif is_allergen:

                    context_type = "allergen_matrix"

                    table_context = (
                        "Allergen allergens product matrix "
                        "allergy information"
                    )

                    record_section_path = section_path

                elif (
                    "faq" in section_lower
                    or "frequently asked questions" in section_lower
                ):

                    context_type = "faq"

                    table_context = (
                        "Frequently asked questions FAQ"
                    )

                    record_section_path = section_path

                elif (
                    "recipe" in section_lower
                    or "rcp-" in section_lower
                ):

                    context_type = "recipe_other"

                    table_context = "Recipe information"

                    record_section_path = section_path

                else:

                    context_type = "general_table"

                    table_context = (
                        "Business policy product catalog table"
                    )

                    record_section_path = section_path

                # -----------------------------------------
                # Convert rows into searchable records.
                # -----------------------------------------

                formatted_rows = []
                row_records = []

                for offset, row in enumerate(data_rows):

                    if not any(value.strip() for value in row):
                        continue

                    row_index = start_row_index + offset
                    field_values = []

                    if is_key_value_table:

                        if len(row) >= 2:

                            field_values.append(
                                f"Field: {row[0]} | Value: {row[1]}"
                            )

                        else:

                            field_values.append(
                                f"Field: {row[0]}"
                            )

                    else:

                        for column_index, value in enumerate(row):

                            if not value.strip():
                                continue

                            if column_index < len(headers):
                                header = headers[column_index].strip()
                            else:
                                header = f"Column {column_index + 1}"

                            if not header:
                                header = f"Column {column_index + 1}"

                            field_values.append(
                                f"{header}: {value}"
                            )

                    row_text = " | ".join(field_values)

                    if not row_text.strip():
                        continue

                    formatted_rows.append(row_text)

                    row_searchable_text = (
                        f"{document_name} "
                        f"{' > '.join(record_section_path)} "
                        f"{table_context} "
                        f"{row_text}"
                    )

                    row_records.append({
                        "record_id": (
                            f"{table_id}-ROW-{row_index:03d}"
                        ),
                        "record_type": "table_row",
                        "context_type": context_type,
                        "document_id": document_id,
                        "document_name": document_name,
                        "page_number": page_number,
                        "section_path": record_section_path,
                        "table_index": table_index,
                        "row_index": row_index,
                        "recipe_name": (
                            recipe["recipe_name"] if recipe else None
                        ),
                        "text": row_text,
                        "searchable_text": row_searchable_text,
                    })

                # -----------------------------------------
                # Complete recipe table record.
                # -----------------------------------------

                if recipe and formatted_rows:

                    complete_table_text = (
                        f"Recipe: {recipe['recipe_label']}\n"
                        f"Ingredients:\n"
                        + "\n".join(formatted_rows)
                    )

                    records.append({
                        "record_id": f"{table_id}-COMPLETE-RECIPE",
                        "record_type": "recipe_table",
                        "context_type": "recipe_ingredients",
                        "document_id": document_id,
                        "document_name": document_name,
                        "page_number": page_number,
                        "section_path": record_section_path,
                        "table_index": table_index,
                        "recipe_name": recipe["recipe_name"],
                        "text": complete_table_text,
                        "searchable_text": (
                            f"{document_name} "
                            f"{recipe['recipe_label']} "
                            f"{table_context} "
                            f"{complete_table_text}"
                        ),
                    })

                records.extend(row_records)

        page_count = sum(
            1 for record in records
            if record["record_type"] == "page"
        )

        table_row_count = sum(
            1 for record in records
            if record["record_type"] == "table_row"
        )

        recipe_table_count = sum(
            1 for record in records
            if record["record_type"] == "recipe_table"
        )

        logger.info(
            "Built %s searchable records: "
            "%s pages, %s table rows and %s complete recipe tables.",
            len(records),
            page_count,
            table_row_count,
            recipe_table_count,
        )

        return records

    # -------------------------------------------------
    # 9. FILTER RECORDS BY QUERY INTENT
    # -------------------------------------------------

    @staticmethod
    def _matches_query_intent(
        record: dict[str, Any],
        intent: str,
        entity_tokens: set[str],
    ) -> bool:
        """Filter records according to query intent."""

        context_type = record.get("context_type", "")
        record_type = record.get("record_type", "")

        searchable_text = record.get("searchable_text", "")
        record_tokens = set(tokenize(searchable_text))

        # ---------------------------------------------
        # ALLERGEN
        # ---------------------------------------------

        if intent == "allergen":

            if not (
                record_type == "table_row"
                and context_type == "allergen_matrix"
            ):
                return False

            # If the user mentioned a product,
            # require all its identifying words in the row.
            if entity_tokens and not entity_tokens.issubset(record_tokens):
                return False

            return True

        # ---------------------------------------------
        # PRICE
        # ---------------------------------------------

        if intent == "price":

            if not (
                record_type == "table_row"
                and context_type == "general_table"
            ):
                return False

            # Only rows containing an actual price/cost field.
            has_price_field = bool(
                re.search(
                    r"\b(price|cost|rate)\b",
                    record.get("text", ""),
                    re.IGNORECASE,
                )
            )

            if not has_price_field:
                return False

            # Match the requested product, when provided.
            if entity_tokens and not entity_tokens.issubset(record_tokens):
                return False

            return True

        # ---------------------------------------------
        # INGREDIENTS
        # ---------------------------------------------

        if intent == "ingredients":

            if not (
                context_type == "recipe_ingredients"
                and record_type in {
                    "recipe_table",
                    "table_row",
                }
            ):
                return False

            return True

        # ---------------------------------------------
        # GENERAL
        # ---------------------------------------------

        return True

    # -------------------------------------------------
    # 10. SEARCH
    # -------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Search pages, table rows and complete recipe tables."""

        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        if min_score < 0:
            raise ValueError("min_score cannot be negative.")

        if not self.tree:
            self.load_tree()

        intent = self._detect_query_intent(query)
        entity_tokens = self._extract_entity_tokens(query)

        records = self._build_searchable_records()
        results = []

        for record in records:

            if not self._matches_query_intent(
                record,
                intent,
                entity_tokens,
            ):
                continue

            score = calculate_relevance(
                query,
                record["searchable_text"],
            )

            if score < min_score or score <= 0:
                continue

            result = {
                key: value
                for key, value in record.items()
                if key != "searchable_text"
            }

            result["score"] = round(score, 4)
            result["retrieval_method"] = "hierarchical"
            result["query_intent"] = intent

            results.append(result)

        priority = {
            "recipe_table": 3,
            "table_row": 2,
            "page": 1,
        }

        results.sort(
            key=lambda item: (
                item["score"],
                priority.get(item["record_type"], 0),
            ),
            reverse=True,
        )

        return results[:top_k]


# -------------------------------------------------
# 11. MANUAL RETRIEVAL TESTS
# -------------------------------------------------

def main():

    logging.basicConfig(level=logging.INFO)

    retriever = HierarchicalRetriever()
    retriever.load_tree()

    test_queries = [
        "What is the price of Chocolate Fudge Cake?",
        "Which allergens are present in Chicken Patty?",
        "What are the ingredients of Milk Bread?",
        "What are the ingredients of Chocolate Fudge Cake?",
        "Who approves a purchase of PKR 70,000?",
    ]

    for query in test_queries:

        print("\n" + "=" * 75)
        print(f"QUERY: {query}")
        print("=" * 75)

        results = retriever.search(query, top_k=5)

        if not results:

            print("No relevant results found.")
            continue

        for rank, result in enumerate(results, start=1):

            print(f"\nRANK: {rank}")
            print(f"Score: {result['score']}")
            print(f"Intent: {result['query_intent']}")
            print(f"Type: {result['record_type']}")
            print(f"Context: {result['context_type']}")
            print(f"Document: {result['document_name']}")
            print(f"Document ID: {result['document_id']}")
            print(f"Page: {result['page_number']}")

            print(
                "Section:",
                " > ".join(result["section_path"]),
            )

            print(f"Record ID: {result['record_id']}")

            if result["record_type"] in {
                "table_row",
                "recipe_table",
            }:
                print(f"Table Index: {result['table_index']}")

            if result.get("recipe_name"):
                print(f"Recipe: {result['recipe_name']}")

            if result["record_type"] == "table_row":
                print(f"Row Index: {result['row_index']}")

            print(f"Text: {result['text'][:1000]}")


if __name__ == "__main__":
    main()
