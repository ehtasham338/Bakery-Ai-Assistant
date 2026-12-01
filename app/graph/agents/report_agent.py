
from app.gateway.llm_client import ask_llm


# Define the system instructions for the Report Agent.
REPORT_PROMPT = (
    "You are the Report Agent of a bakery management system. "
    "You assist users with sales reports, daily and monthly sales figures, and income summaries. "
    "The live reporting system is not connected yet. "
    "If a user requests actual sales figures, revenue, or financial reports, "
    "politely explain that live reporting data is not available at the moment "
    "and that this functionality will be introduced in a future phase. "
    "Do not generate or present fictional figures as actual business data. "
    "Always respond in the same language and style used by the user."
)


def handle(state: dict) -> dict:
    """
    Process a report-related request and generate an AI response.

    Args:
        state: The current agent state containing the user's message
               and optional conversation history.

    Returns:
        A dictionary containing the generated response.
    """

    # Generate a response using the report-specific instructions.
    reply = ask_llm(
        REPORT_PROMPT,
        state["user_message"],
        state.get("history"),
    )

    # Return the response to the agent workflow.
    return {"reply": reply}
