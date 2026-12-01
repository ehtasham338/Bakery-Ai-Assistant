
import asyncio
from types import SimpleNamespace

import app.graph.agents.inventory_agent as inventory_agent


class FakeMCPClient:

    async def get_llm_tools(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": "get_inventory",
                    "description": "Get inventory.",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                    },
                },
            }
        ]

    async def call_tool(self, tool_name, arguments):
        return SimpleNamespace(
            isError=False,
            structuredContent={
                "success": True,
                "items": [],
            },
            content=[],
        )


class FakeAssistantMessage:

    def __init__(self):
        self.content = None
        self.tool_calls = [
            SimpleNamespace(
                id="call_1",
                function=SimpleNamespace(
                    name="get_inventory",
                    arguments="{}",
                ),
            )
        ]

    def model_dump(self, exclude_none=True):
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_inventory",
                        "arguments": "{}",
                    },
                }
            ],
        }


def main():

    llm_call_count = 0

    def fake_llm_response(messages, tools, tool_choice="auto"):
        nonlocal llm_call_count
        llm_call_count += 1

        # Always request another tool call.
        return FakeAssistantMessage()

    inventory_agent.get_llm_tool_response = fake_llm_response

    async def run_test():

        result = await inventory_agent.handle(
            {
                "user_message": "Check inventory.",
                "history": [],
                "mcp_client": FakeMCPClient(),
            }
        )

        print("\nMAXIMUM TOOL ROUNDS TEST\n")
        print("LLM rounds:", llm_call_count)
        print("Response:", result["reply"])

        if (
            llm_call_count == inventory_agent.MAX_TOOL_ROUNDS
            and "tool-calling limit" in result["reply"]
        ):
            print("\nPASSED: Agent stopped at maximum tool rounds.")
        else:
            print("\nFAILED: Maximum tool round limit test failed.")

    asyncio.run(run_test())


if __name__ == "__main__":
    main()
