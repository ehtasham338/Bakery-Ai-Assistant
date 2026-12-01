
import json
import logging

from app.gateway.llm_client import get_llm_tool_response
from app.guardrails.inventory_accuracy import validate_inventory_answer


logger = logging.getLogger("bakery_ai.inventory_agent")

MAX_TOOL_ROUNDS = 5


INVENTORY_PROMPT = (
    "You are the Inventory Agent of a bakery management system. "
    "You answer questions about products, stock levels, prices, "
    "and inventory categories. "

    "Use available MCP tools to retrieve live inventory information. "

    "IMPORTANT INVENTORY ACCURACY RULES: "
    "1. Use ONLY the data returned by MCP tools. "
    "Never invent products, quantities, prices, or categories. "

    "2. If a requested product is not present in the returned inventory "
    "items, say that the product is not listed in the current inventory. "
    "Do NOT say its stock quantity is zero. "

    "3. If a product exists in the inventory and its stock quantity "
    "is exactly zero, clearly say that the product is out of stock. "

    "4. If a product exists and its stock quantity is greater than zero, "
    "report its actual available quantity. "

    "5. If requested information is missing from the API response, "
    "explain that the information is unavailable. "

    "6. Never invent currency symbols or currency names. "

    "7. Do not display internal image paths, API fields, or technical "
    "metadata unless the user specifically asks for them. "

    "8. If the MCP tool returns an error, do not invent an answer. "

    "Always respond in the same language and style used by the user. "

    "9. Inventory API results may be paginated. "
    "Do not assume that a product does not exist just because "
    "it is missing from the current page. "

    "10. If a requested product is not found in the returned items, "
    "call get_inventory again using the search parameter with "
    "the requested product name before concluding that it is not listed. "

    "11. Only say that a product is not listed after checking "
    "the search results and confirming that no matching product exists. "

    "12. Do not report the current page's stock total as the "
    "total stock of the entire bakery inventory. "
    "Only report totals when all relevant inventory records "
    "have been retrieved."
)


async def handle(state: dict) -> dict:
    """
    Process inventory requests using iterative MCP tool calling
    and final answer accuracy validation.
    """

    mcp_client = state.get("mcp_client")

    if mcp_client is None:
        logger.error("MCP client is not available in agent state.")

        return {
            "reply": "Inventory service is currently unavailable."
        }

    logger.info("Inventory agent execution started.")

    try:
        # Step 1: Discover available MCP tools.
        llm_tools = await mcp_client.get_llm_tools()

        if not llm_tools:
            logger.error("No MCP tools are available.")
            raise RuntimeError("No MCP tools are available.")

        logger.info(
            "MCP tools discovered successfully. Tool count: %d",
            len(llm_tools),
        )

        # Step 2: Prepare conversation messages.
        messages = [
            {
                "role": "system",
                "content": INVENTORY_PROMPT,
            }
        ]

        if state.get("history"):
            messages.extend(state["history"])

        messages.append(
            {
                "role": "user",
                "content": state["user_message"],
            }
        )

        # Preserve verified inventory records from MCP.
        inventory_facts = []

        # Step 3: Get allowed MCP tool names.
        allowed_tools = {
            tool["function"]["name"]
            for tool in llm_tools
        }

        # Step 4: Iteratively process LLM tool calls.
        for round_number in range(1, MAX_TOOL_ROUNDS + 1):

            logger.info(
                "Starting inventory tool-calling round %d/%d.",
                round_number,
                MAX_TOOL_ROUNDS,
            )

            assistant_message = get_llm_tool_response(
                messages=messages,
                tools=llm_tools,
                tool_choice="auto",
            )

            # If the LLM does not request a tool,
            # its response is the final answer.
            if not assistant_message.tool_calls:

                final_answer = (
                    assistant_message.content
                    or "I could not process your inventory request."
                )

                # Step 5: Validate final LLM answer.
                is_valid, validated_answer = validate_inventory_answer(
                    answer=final_answer,
                    inventory_facts=inventory_facts,
                )

                if not is_valid:
                    logger.warning(
                        "Inventory agent rejected an inaccurate LLM response."
                    )

                    return {
                        "reply": validated_answer
                    }

                logger.info(
                    "Inventory agent completed successfully "
                    "after %d round(s).",
                    round_number,
                )

                return {
                    "reply": validated_answer
                }

            # Save the assistant's tool-call message.
            messages.append(
                assistant_message.model_dump(
                    exclude_none=True
                )
            )

            # Step 6: Execute all requested tool calls.
            for tool_call in assistant_message.tool_calls:

                tool_name = tool_call.function.name

                if tool_name not in allowed_tools:
                    logger.warning(
                        "LLM requested an unregistered MCP tool."
                    )
                    raise ValueError("Unknown MCP tool selected.")

                tool_arguments = json.loads(
                    tool_call.function.arguments or "{}"
                )

                if not isinstance(tool_arguments, dict):
                    logger.warning(
                        "Invalid arguments received for MCP tool."
                    )
                    raise ValueError("Invalid MCP tool arguments.")

                logger.info(
                    "Executing MCP tool: %s",
                    tool_name,
                )

                result = await mcp_client.call_tool(
                    tool_name=tool_name,
                    arguments=tool_arguments,
                )

                if result.isError:
                    logger.error(
                        "MCP tool execution returned an error: %s",
                        tool_name,
                    )
                    raise RuntimeError("MCP tool execution failed.")

                # Step 7: Extract MCP response.
                if result.structuredContent is not None:
                    tool_result = result.structuredContent

                else:
                    tool_result = None

                    for content in result.content or []:
                        if content.type == "text":
                            tool_result = json.loads(content.text)
                            break

                if not isinstance(tool_result, dict):
                    logger.error(
                        "MCP tool returned an invalid response: %s",
                        tool_name,
                    )
                    raise ValueError("Invalid MCP tool response.")

                if not tool_result.get("success"):
                    logger.error(
                        "Inventory API reported an unsuccessful result."
                    )
                    raise RuntimeError(
                        "Inventory API returned an error."
                    )

                # Step 8: Preserve inventory facts for validation.
                items = tool_result.get("items", [])

                if not isinstance(items, list):
                    raise ValueError(
                        "Invalid inventory items returned by MCP."
                    )

                for item in items:
                    if isinstance(item, dict):
                        inventory_facts.append(item)

                logger.info(
                    "MCP tool executed successfully: %s",
                    tool_name,
                )

                # Add tool result to conversation.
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

        # Step 9: Stop if maximum tool rounds are exhausted.
        logger.warning(
            "Inventory agent reached maximum tool-calling limit: %d.",
            MAX_TOOL_ROUNDS,
        )

        return {
            "reply": (
                "I could not complete the inventory request "
                "within the allowed tool-calling limit. "
                "Please try a simpler request."
            )
        }

    except Exception:
        logger.exception(
            "Unexpected error occurred during inventory agent execution."
        )

        return {
            "reply": (
                "Sorry, I could not retrieve the live inventory information "
                "right now. Please try again later."
            )
        }
