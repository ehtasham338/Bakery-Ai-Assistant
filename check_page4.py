
import json
from pathlib import Path

tree = json.loads(
    Path("data/document_tree.json").read_text(encoding="utf-8")
)

stack = [tree]

while stack:
    node = stack.pop()
    metadata = node.get("metadata", {})

    if (
        node.get("type") == "page"
        and metadata.get("page_number") == 4
        and "RCP-002" in str(metadata.get("section_path", []))
    ):
        print("\nRECIPE PDF - PAGE 4")
        print("=" * 70)

        for table in node.get("children", []):
            if table.get("type") == "table":
                table_metadata = table.get("metadata", {})

                print("\nTABLE INDEX:", table_metadata.get("table_index"))
                print("TABLE BBOX:", table_metadata.get("bbox"))
                print("TABLE ROWS:")

                for row in table_metadata.get("rows", []):
                    print(row)

    stack.extend(node.get("children", []))
