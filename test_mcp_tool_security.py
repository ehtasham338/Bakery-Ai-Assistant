
import asyncio
import json

from app.mcp_client.client import BakeryMCPClient


def extract_tool_result(result):
    """Extract the response returned by the MCP server."""

    if result.structuredContent is not None:
        return result.structuredContent

    for content in result.content or []:
        if content.type == "text":
            return json.loads(content.text)

    raise ValueError("No valid response received from MCP server.")


async def main():

    client = BakeryMCPClient()

    try:
        print("\nConnecting to MCP server...")

        await client.connect()

        print("MCP connection successful.")

        # TEST 1: Invalid arguments
        print("\nTEST 1: Invalid arguments")

        try:
            await client.call_tool(
                tool_name="get_inventory",
                arguments={
                    "page": -5,
                    "page_size": 100,
                },
            )

            raise AssertionError("Invalid arguments were accepted.")

        except ValueError as error:
            print("PASSED: Invalid arguments blocked.")
            print("Reason:", error)

        # TEST 2: Search for an existing product
        print("\nTEST 2: Search existing product - Cookies")

        result = await client.call_tool(
            tool_name="get_inventory",
            arguments={
                "page": 1,
                "page_size": 100,
                "search": "Cookies",
                "category_id": 0,
            },
        )

        if result.isError:
            raise RuntimeError("MCP returned an error for Cookies search.")

        tool_data = extract_tool_result(result)

        if not tool_data.get("success"):
            raise AssertionError(f"Inventory request failed: {tool_data}")

        items = tool_data.get("items", [])

        matching_items = [
            item for item in items
            if "cookies" in item.get("name", "").casefold()
        ]

        if not matching_items:
            raise AssertionError(
                "Cookies search returned no matching product."
            )

        print("PASSED: Cookies search returned matching product.")

        for item in matching_items:
            print(
                item["name"],
                "| Stock:",
                item["inStock"],
                "| Price:",
                item["price"],
            )

        # TEST 3: Search for a nonexistent product
        print("\nTEST 3: Search nonexistent product")

        result = await client.call_tool(
            tool_name="get_inventory",
            arguments={
                "page": 1,
                "page_size": 100,
                "search": "NonExistingBakeryProduct123",
                "category_id": 0,
            },
        )

        if result.isError:
            raise RuntimeError(
                "MCP returned an error for nonexistent product search."
            )

        tool_data = extract_tool_result(result)

        if not tool_data.get("success"):
            raise AssertionError(f"Inventory request failed: {tool_data}")

        items = tool_data.get("items", [])

        if items:
            raise AssertionError(
                "Expected no matching products, but API returned items."
            )

        print("PASSED: Nonexistent product returned no matching items.")

        print("\nALL MCP SEARCH TESTS COMPLETED.")

    finally:
        await client.disconnect()
        print("\nMCP connection closed.")


if __name__ == "__main__":
    asyncio.run(main())
