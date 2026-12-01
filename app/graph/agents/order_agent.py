
from app.gateway.llm_client import ask_llm


# Define the system instructions for the Order Agent.
ORDER_PROMPT = (
    "You are the Order Agent of a bakery management system. "
    "You assist users with placing orders, checking order statuses, and handling cancellations. "
    "The live order management system is not connected yet. "
    "If a user requests an actual order action, such as placing, updating, or cancelling an order, "
    "politely explain that this functionality will be available in a future phase. "
    "Do not claim that any real order action has been completed. "
    "Always respond in the same language and style used by the user."
)


def handle(state: dict) -> dict:
    """
    Process an order-related request and generate an AI response.

    Args:
        state: The current agent state containing the user's message
               and optional conversation history.

    Returns:
        A dictionary containing the generated response.
    """

    # Generate a response using the order-specific instructions.
    reply = ask_llm(
        ORDER_PROMPT,
        state["user_message"],
        state.get("history"),
    )

    # Return the response to the agent workflow.
    return {"reply": reply}
