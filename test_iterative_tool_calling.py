
import asyncio
import json

from types import SimpleNamespace

import app.graph.agents.inventory_agent as inventory_agent


class FakeMCPClient:

    def __init__(self):
        self.actual_stock = 6

    async def get_llm_tools(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": "get_inventory",
                    "description": "Get bakery inventory.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "search": {"type": "string"}
                        },
                    },
                },
            }
        ]

    async def call_tool(self, tool_name, arguments):
        return SimpleNamespace(
            isError=False,
            structuredContent={
                "success": True,
                "items": [
                    {
                        "name": "Cookies",
                        "inStock": self.actual_stock,
                    }
                ],
            },
            content=[],
        )


class FakeAssistantMessage:

    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls or []

    def model_dump(self, exclude_none=True):
        return {
            "role": "assistant",
            "content": self.content,
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    },
                }
                for call in self.tool_calls
            ],
        }


def create_tool_call():
    return SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(
            name="get_inventory",
            arguments=json.dumps({"search": "Cookies"}),
        ),
    )


async def main():

    fake_mcp = FakeMCPClient()

    llm_responses = [
        FakeAssistantMessage(
            tool_calls=[create_tool_call()]
        ),

        # Intentionally incorrect LLM answer.
        FakeAssistantMessage(
            content="Cookies stock is 10."
        ),
    ]

    llm_call_count = 0

    def fake_llm_response(messages, tools, tool_choice="auto"):
        nonlocal llm_call_count

        response = llm_responses[llm_call_count]
        llm_call_count += 1

        return response

    original_llm_function = inventory_agent.get_llm_tool_response

    inventory_agent.get_llm_tool_response = fake_llm_response

    try:
        result = await inventory_agent.handle(
            {
                "user_message": "How many Cookies are available?",
                "history": [],
                "mcp_client": fake_mcp,
            }
        )

        actual_stock = fake_mcp.actual_stock
        final_reply = result["reply"]

        print("\nLLM RESPONSE ACCURACY TEST\n")

        print("Actual MCP stock:", actual_stock)
        print("LLM final response:", final_reply)

        if final_reply == "Cookies stock is 10.":
            print(
                "\nVULNERABILITY CONFIRMED: "
                "Agent accepted an incorrect LLM quantity."
            )
        else:
            print(
                "\nRESULT: Agent did not return the simulated "
                "incorrect answer."
            )

    finally:
        inventory_agent.get_llm_tool_response = original_llm_function


if __name__ == "__main__":
    asyncio.run(main())
