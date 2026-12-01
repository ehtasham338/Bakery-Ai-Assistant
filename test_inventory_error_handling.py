
import asyncio
from unittest.mock import AsyncMock, patch

from app.graph.agents.inventory_agent import handle


class FakeMCPResult:
    """Simulate an MCP tool execution error."""

    isError = True
    structuredContent = None
    content = []


async def test_mcp_client_unavailable():
    """Test when MCP client is unavailable."""

    print("\nTEST 1: MCP client unavailable")

    state = {
        "mcp_client": None,
        "user_message": "How many Cookies are available?",
        "history": [],
    }

    result = await handle(state)

    print("Response:", result["reply"])

    assert result["reply"] == (
        "Inventory service is currently unavailable."
    )

    print("PASSED: MCP unavailable handled safely.")


async def test_mcp_tool_execution_failure():
    """Test when MCP tool execution fails."""

    print("\nTEST 2: MCP tool execution failure")

    fake_mcp_client = AsyncMock()

    fake_mcp_client.get_llm_tools.return_value = [
        {
            "type": "function",
            "function": {
                "name": "get_inventory",
                "description": "Get inventory information",
                "parameters": {
                    "type": "object",
                    "properties": {},
                },
            },
        }
    ]

    fake_tool_call = type(
        "ToolCall",
        (),
        {
            "id": "call_123",
            "function": type(
                "Function",
                (),
                {
                    "name": "get_inventory",
                    "arguments": "{}",
                },
            )(),
        },
    )()

    fake_assistant_message = type(
        "AssistantMessage",
        (),
        {
            "tool_calls": [fake_tool_call],
            "model_dump": lambda self, **kwargs: {
                "role": "assistant",
                "content": None,
            },
        },
    )()

    fake_mcp_client.call_tool.return_value = FakeMCPResult()

    state = {
        "mcp_client": fake_mcp_client,
        "user_message": "How many Cookies are available?",
        "history": [],
    }

    with patch(
        "app.graph.agents.inventory_agent.get_llm_tool_response",
        return_value=fake_assistant_message,
    ):

        result = await handle(state)

    print("Response:", result["reply"])

    assert "could not retrieve" in result["reply"].lower()

    fake_mcp_client.call_tool.assert_awaited_once()

    print("PASSED: MCP tool failure handled safely.")


async def test_llm_failure():
    """Test when LLM/Groq execution fails."""

    print("\nTEST 3: LLM execution failure")

    fake_mcp_client = AsyncMock()

    fake_mcp_client.get_llm_tools.return_value = [
        {
            "type": "function",
            "function": {
                "name": "get_inventory",
                "description": "Get inventory information",
                "parameters": {
                    "type": "object",
                    "properties": {},
                },
            },
        }
    ]

    state = {
        "mcp_client": fake_mcp_client,
        "user_message": "How many Cookies are available?",
        "history": [],
    }

    with patch(
        "app.graph.agents.inventory_agent.get_llm_tool_response",
        side_effect=RuntimeError("Simulated Groq API failure"),
    ):

        result = await handle(state)

    print("Response:", result["reply"])

    assert "could not retrieve" in result["reply"].lower()

    fake_mcp_client.call_tool.assert_not_awaited()

    print("PASSED: LLM failure handled safely.")


if __name__ == "__main__":

    asyncio.run(test_mcp_client_unavailable())

    asyncio.run(test_mcp_tool_execution_failure())

    asyncio.run(test_llm_failure())

    print("\nALL ERROR HANDLING TESTS COMPLETED.")
