
from contextlib import AsyncExitStack
from pathlib import Path
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class BakeryMCPClient:
    """
    Manages the connection between the AI application and Bakery MCP Server.
    """

    def __init__(self):
        self.session = None
        self.exit_stack = AsyncExitStack()

    async def connect(self):
        """
        Start the MCP server and initialize the client session.
        """

        server_params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "mcp_server.bakery_tools"],
            cwd=str(PROJECT_ROOT),
        )

        read_stream, write_stream = await self.exit_stack.enter_async_context(
            stdio_client(server_params)
        )

        self.session = await self.exit_stack.enter_async_context(
            ClientSession(read_stream, write_stream)
        )

        await self.session.initialize()

    async def list_tools(self):
        """
        Retrieve the tools exposed by the MCP server.
        """

        if self.session is None:
            raise RuntimeError("MCP client is not connected.")

        return await self.session.list_tools()

    async def get_llm_tools(self):
        """
        Convert MCP tools into LiteLLM/OpenAI function-calling format.
        """

        tools_result = await self.list_tools()

        llm_tools = []

        for tool in tools_result.tools:
            llm_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description or "",
                        "parameters": tool.inputSchema,
                    },
                }
            )

        return llm_tools

    def validate_tool_arguments(
        self,
        tool_name: str,
        arguments: dict,
    ) -> dict:
        """
        Validate MCP tool names and arguments before execution.
        """

        # Only explicitly approved tools can be executed.
        if tool_name != "get_inventory":
            raise ValueError("Tool is not allowed.")

        # Arguments must be a dictionary.
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a dictionary.")

        # Define allowed arguments for get_inventory.
        allowed_arguments = {
            "page",
            "page_size",
            "search",
            "category_id",
        }

        # Reject unexpected arguments.
        unexpected_arguments = set(arguments.keys()) - allowed_arguments

        if unexpected_arguments:
            raise ValueError("Unexpected tool arguments.")

        # Validate page.
        if "page" in arguments:
            page = arguments["page"]

            if type(page) is not int or page < 1:
                raise ValueError("Page must be a positive integer.")

        # Validate page_size.
        if "page_size" in arguments:
            page_size = arguments["page_size"]

            if (
                type(page_size) is not int
                or not 1 <= page_size <= 100
            ):
                raise ValueError(
                    "Page size must be an integer between 1 and 100."
                )

        # Validate search.
        if "search" in arguments:
            search = arguments["search"]

            if not isinstance(search, str):
                raise ValueError("Search must be a string.")

            if len(search) > 100:
                raise ValueError("Search cannot exceed 100 characters.")

        # Validate category_id.
        if "category_id" in arguments:
            category_id = arguments["category_id"]

            if type(category_id) is not int or category_id < 0:
                raise ValueError(
                    "Category ID must be a non-negative integer."
                )

        # Return validated arguments.
        return arguments

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict | None = None,
    ):
        """
        Validate and execute an MCP tool.
        """

        if self.session is None:
            raise RuntimeError("MCP client is not connected.")

        # Step 1: Normalize missing arguments.
        if arguments is None:
            arguments = {}

        # Step 2: Validate tool name and arguments.
        validated_arguments = self.validate_tool_arguments(
            tool_name=tool_name,
            arguments=arguments,
        )

        # Step 3: Execute MCP tool only after validation.
        return await self.session.call_tool(
            tool_name,
            arguments=validated_arguments,
        )

    async def disconnect(self):
        """
        Close the MCP client session and server process.
        """

        await self.exit_stack.aclose()
        self.session = None
