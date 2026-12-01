
import os

import litellm
from dotenv import load_dotenv

# Load environment variables from the .env file.
load_dotenv()

# Define the LLM provider and model.
MODEL = "groq/openai/gpt-oss-120b"

# Default system instructions for the bakery management assistant.
SYSTEM_PROMPT = (
    "You are the AI assistant of a bakery management system. "
    "You help bakery staff with products, inventory, orders, invoices, and reports. "
    "Always respond in the same language and style used by the user, "
    "whether it is English, Urdu, or Roman Urdu."
)


def get_llm_response(messages: list) -> str:
    """
    Generate an AI response using the provided conversation messages.

    Args:
        messages: A list containing system instructions and conversation messages.

    Returns:
        The generated response from the language model.
    """
    response = litellm.completion(
        model=MODEL,
        messages=messages,
        api_key=os.getenv("GROQ_API_KEY"),
    )

    return response.choices[0].message.content


def ask_llm(
    system_prompt: str,
    user_message: str,
    history: list | None = None,
) -> str:
    """
    Generate an AI response using a custom system prompt and conversation history.

    This function can be used by different agents with their own system instructions.

    Args:
        system_prompt: Instructions that define the agent's behavior.
        user_message: The latest message provided by the user.
        history: Previous conversation messages, if available.

    Returns:
        The generated response from the language model.
    """

    # Initialize the conversation with the system instructions.
    messages = [
        {"role": "system", "content": system_prompt}
    ]

    # Include previous conversation messages when available.
    if history:
        messages.extend(history)

    # Add the latest user message.
    messages.append(
        {"role": "user", "content": user_message}
    )

    # Send the conversation to the language model.
    response = litellm.completion(
        model=MODEL,
        messages=messages,
        api_key=os.getenv("GROQ_API_KEY"),
    )

    return response.choices[0].message.content





def get_llm_tool_response(
    messages: list,
    tools: list,
    tool_choice: str = "auto",
):
    """
    Ask the LLM to respond or select an available tool.

    Args:
        messages: Conversation messages.
        tools: Available tool definitions.
        tool_choice: Controls tool selection.

    Returns:
        The assistant message, including tool calls if requested.
    """

    response = litellm.completion(
        model=MODEL,
        messages=messages,
        tools=tools,
        tool_choice=tool_choice,
        api_key=os.getenv("GROQ_API_KEY"),
    )

    return response.choices[0].message
