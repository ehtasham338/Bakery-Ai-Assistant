
import asyncio
import json

from app.mcp_client.client import BakeryMCPClient
from app.gateway.llm_client import get_llm_tool_response


SYSTEM_PROMPT = """
You are an AI assistant for a bakery management system.

You answer questions about products, stock quantities, prices,
and inventory using the available tools.

Rules:
1. Use get_inventory when inventory information is required.
2. Never invent inventory quantities or prices.
3. Use only the data returned by the tool.
4. Do not invent currency symbols or currency names.
5. Respond in the same language and style as the user.
"""


async def main():
    client = BakeryMCPClient()

    try:
        # Step 1: Connect to MCP Server.
        print("Connecting to MCP Server...")

        await client.connect()

        print("MCP Client connected successfully!")

        # Step 2: Retrieve LLM-compatible MCP tools.
        print("\nRetrieving MCP tools for LLM...")

        llm_tools = await client.get_llm_tools()

        # Step 3: Prepare conversation messages.
        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": "How many Cookies are available in stock?",
            },
        ]

        # Step 4: Ask LLM to select a tool.
        print("\nSending user question to Groq LLM...")

        assistant_message = get_llm_tool_response(
            messages=messages,
            tools=llm_tools,
            tool_choice="auto",
        )

        # Step 5: Execute selected MCP tools.
        if assistant_message.tool_calls:

            # Add the assistant's tool-call message to conversation history.
            messages.append(
                assistant_message.model_dump(exclude_none=True)
            )

            for tool_call in assistant_message.tool_calls:

                tool_name = tool_call.function.name

                tool_arguments = json.loads(
                    tool_call.function.arguments
                )

                print("\nLLM Selected Tool:", tool_name)

                print("LLM Generated Arguments:")
                print(json.dumps(tool_arguments, indent=2))

                # Validate selected tool.
                allowed_tools = {
                    tool["function"]["name"]
                    for tool in llm_tools
                }

                if tool_name not in allowed_tools:
                    raise ValueError("LLM selected an unknown tool.")

                # Execute MCP tool.
                print("\nExecuting MCP Tool...")

                result = await client.call_tool(
                    tool_name=tool_name,
                    arguments=tool_arguments,
                )

                if result.isError:
                    raise RuntimeError("MCP tool execution failed.")

                # Extract MCP tool result.
                if result.structuredContent is not None:
                    tool_result = result.structuredContent

                else:
                    tool_result = None

                    for content in result.content:
                        if content.type == "text":
                            tool_result = json.loads(content.text)
                            break

                if tool_result is None:
                    raise ValueError("MCP tool returned no usable result.")

                print("\nMCP Tool Result:")
                print(
                    json.dumps(
                        tool_result,
                        indent=2,
                        ensure_ascii=False,
                    )
                )

                # Add tool result to conversation history.
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(
                            tool_result,
                            ensure_ascii=False,
                        ),
                    }
                )

            # Step 6: Ask LLM to generate the final answer.
            print("\nSending tool result back to Groq LLM...")

            final_message = get_llm_tool_response(
                messages=messages,
                tools=llm_tools,
                tool_choice="none",
            )

            print("\nFinal AI Response:")
            print(final_message.content)

        else:
            print("\nLLM Response:")
            print(assistant_message.content)

    except Exception as e:
        print("\nError:", str(e))

    finally:
        await client.disconnect()
        print("\nMCP Client disconnected.")


if __name__ == "__main__":
    asyncio.run(main())
