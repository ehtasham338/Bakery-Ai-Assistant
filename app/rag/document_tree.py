
import json
import logging
from pathlib import Path
from typing import Any

from app.rag.document_processor import process_documents


logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TREE_OUTPUT_PATH = PROJECT_ROOT / "data" / "document_tree.json"


def get_page_metadata(page: dict) -> dict:
    """
    Safely retrieve page metadata.
    """

    metadata = page.get("metadata", {})

    if not isinstance(metadata, dict):
        return {}

    return metadata


def normalize_section_path(metadata: dict) -> list[str]:
    """
    Convert section_path into a clean list of section names.
    """

    section_path = metadata.get("section_path")

    if isinstance(section_path, (list, tuple)):
        sections = [str(item).strip() for item in section_path if str(item).strip()]

    elif isinstance(section_path, str) and section_path.strip():
        sections = [
            item.strip()
            for item in section_path.replace(" > ", "/").split("/")
            if item.strip()
        ]

    else:
        section = metadata.get("section")

        if isinstance(section, str) and section.strip():
            sections = [section.strip()]
        else:
            sections = []

    if not sections:
        sections = ["Unclassified Section"]

    return sections


def create_node(
    node_id: str,
    name: str,
    node_type: str,
    metadata: dict | None = None,
) -> dict:
    """
    Create a standard document tree node.
    """

    return {
        "id": node_id,
        "name": name,
        "type": node_type,
        "metadata": metadata or {},
        "children": [],
    }


def find_or_create_child(
    parent: dict,
    node_id: str,
    name: str,
    node_type: str,
    metadata: dict | None = None,
) -> dict:
    """
    Find an existing child node or create a new one.
    """

    for child in parent["children"]:
        if child["id"] == node_id:
            return child

    new_node = create_node(
        node_id=node_id,
        name=name,
        node_type=node_type,
        metadata=metadata,
    )

    parent["children"].append(new_node)

    return new_node


def serialize_table(table: dict) -> dict:
    """
    Convert extracted table data into JSON-safe metadata.
    """

    rows = table.get("rows", [])

    safe_rows = []

    for row in rows:
        if isinstance(row, (list, tuple)):
            safe_rows.append([
                "" if cell is None else str(cell)
                for cell in row
            ])
        else:
            safe_rows.append([str(row)])

    return {
        "table_index": table.get("table_index"),
        "bbox": table.get("bbox"),
        "rows": safe_rows,
    }


def add_page_to_tree(
    document_node: dict,
    page: dict,
    metadata: dict,
) -> None:
    """
    Add a page under its corresponding section hierarchy.
    """

    document_id = str(
        metadata.get("document_id", "UNKNOWN-DOCUMENT")
    )

    page_number = metadata.get("page_number", 0)

    section_names = normalize_section_path(metadata)

    current_node = document_node

    current_path = []

    for section_name in section_names:
        current_path.append(section_name)

        section_id = (
            f"{document_id}-SECTION-"
            + "-".join(
                item.replace(" ", "_")
                for item in current_path
            )
        )

        current_node = find_or_create_child(
            parent=current_node,
            node_id=section_id,
            name=section_name,
            node_type="section",
        )

    page_id = f"{document_id}-PAGE-{page_number:03d}"

    page_node = create_node(
        node_id=page_id,
        name=f"Page {page_number}",
        node_type="page",
       
metadata={
    "document_id": document_id,
    "page_number": page_number,
    "total_pages": metadata.get("total_pages"),
    "content_type": metadata.get("content_type"),
    "section_path": section_names,
    "character_count": metadata.get("character_count"),

    # Preserve page text for hierarchical retrieval.
    "content": page.get("content", ""),
    "retrieval_text": page.get("retrieval_text", ""),
},

    )

    current_node["children"].append(page_node)

    # Add table references under the corresponding page.
    for table in page.get("tables", []):
        table_data = serialize_table(table)

        table_index = table_data.get("table_index", 0)

        table_node = create_node(
            node_id=f"{page_id}-TABLE-{table_index}",
            name=f"Table {table_index}",
            node_type="table",
            metadata=table_data,
        )

        page_node["children"].append(table_node)


def build_document_tree() -> dict:
    """
    Build a hierarchical tree from all processed PDF pages.
    """

    logger.info("Starting document tree construction.")

    processed_pages = process_documents()

    root = create_node(
        node_id="BAKERY-KNOWLEDGE-BASE",
        name="Bakery Knowledge Base",
        node_type="root",
    )

    document_nodes = {}

    for page in processed_pages:

        metadata = get_page_metadata(page)

        document_id = str(
            metadata.get("document_id", "UNKNOWN-DOCUMENT")
        )

        document_name = metadata.get(
            "document_name",
            document_id,
        )

        if document_id not in document_nodes:

            document_node = create_node(
                node_id=document_id,
                name=document_name,
                node_type="document",
                metadata={
                    "document_id": document_id,
                    "document_name": document_name,
                    "source_type": metadata.get("source_type", "pdf"),
                    "total_pages": metadata.get("total_pages"),
                },
            )

            document_nodes[document_id] = document_node
            root["children"].append(document_node)

        add_page_to_tree(
            document_node=document_nodes[document_id],
            page=page,
            metadata=metadata,
        )

    return root


def save_document_tree(tree: dict) -> None:
    """
    Save the complete document tree as JSON.
    """

    TREE_OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with TREE_OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            tree,
            file,
            indent=4,
            ensure_ascii=False,
        )

    logger.info("Document tree saved: %s", TREE_OUTPUT_PATH)


def count_nodes(node: dict) -> dict:
    """
    Count documents, sections, pages and tables
    recursively throughout the document tree.
    """

    counts = {
        "documents": 0,
        "sections": 0,
        "pages": 0,
        "tables": 0,
    }

    node_type_mapping = {
        "document": "documents",
        "section": "sections",
        "page": "pages",
        "table": "tables",
    }

    node_type = node.get("type")

    if node_type in node_type_mapping:
        count_key = node_type_mapping[node_type]
        counts[count_key] += 1

    for child in node.get("children", []):
        child_counts = count_nodes(child)

        for key in counts:
            counts[key] += child_counts[key]

    return counts

def print_tree(
    node: dict,
    level: int = 0,
    max_depth: int = 4,
) -> None:
    """
    Print a readable preview of the document hierarchy.
    """

    indentation = "    " * level

    print(
        f"{indentation}- [{node['type'].upper()}] {node['name']}"
    )

    if level >= max_depth:
        if node.get("children"):
            print(f"{indentation}    ...")
        return

    for child in node.get("children", []):
        print_tree(
            node=child,
            level=level + 1,
            max_depth=max_depth,
        )


def main() -> None:

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(name)s: %(message)s",
    )

    tree = build_document_tree()

    save_document_tree(tree)

    counts = count_nodes(tree)

    print("\nDOCUMENT TREE SUMMARY")
    print("---------------------")

    for name, count in counts.items():
        print(f"{name.capitalize()}: {count}")

    print("\nDOCUMENT TREE PREVIEW")
    print("---------------------")

    print_tree(tree)

    print("\nDocument tree construction completed.")


if __name__ == "__main__":
    main()
