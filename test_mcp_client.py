
import asyncio
import json

from app.mcp_client.client import BakeryMCPClient


async def main():
    client = BakeryMCPClient()

    try:
        print("Connecting to MCP Server...")

        await client.connect()

        print("MCP Client connected successfully!")

        # Step 1: Retrieve available MCP tools.
        print("\nRetrieving available MCP tools...")

        tools_result = await client.list_tools()

        for tool in tools_result.tools:
            print("\nTool Name:", tool.name)
            print("Description:", tool.description)
            print("Input Schema:")

            print(
                json.dumps(
                    tool.inputSchema,
                    indent=2,
                )
            )

        # Step 2: Convert MCP tools into LLM-compatible format.
        print("\nConverting MCP tools for LLM...")

        llm_tools = await client.get_llm_tools()

        print(
            json.dumps(
                llm_tools,
                indent=2,
                ensure_ascii=False,
            )
        )

        # Step 3: Execute the inventory tool.
        print("\nCalling get_inventory tool...")

        result = await client.call_tool(
            tool_name="get_inventory",
            arguments={
                "page": 1,
                "page_size": 100,
                "search": "",
                "category_id": 0,
            },
        )

        print("\nInventory Tool Result:")

        if result.isError:
            print("\nTool execution returned an error.")

        else:
            for content in result.content:
                if content.type == "text":
                    try:
                        data = json.loads(content.text)

                        print(
                            json.dumps(
                                data,
                                indent=2,
                                ensure_ascii=False,
                            )
                        )

                    except json.JSONDecodeError:
                        print(content.text)

    except Exception as e:
        print(f"Error: {e}")

    finally:
        await client.disconnect()
        print("\nMCP Client disconnected.")


if __name__ == "__main__":
    asyncio.run(main())
