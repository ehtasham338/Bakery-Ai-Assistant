
import re

from app.gateway.llm_client import ask_llm
from app.rag.rag_pipeline import RAGPipeline


# General conversation instructions.
KNOWLEDGE_PROMPT = (
    "You are the Knowledge Agent of a bakery management system. "
    "You assist users with general bakery-related questions and greetings. "
    "Provide clear, helpful, and accurate information in a friendly tone. "
    "Always respond in the same language and style used by the user, "
    "whether it is English, Urdu, or Roman Urdu."
)


# Create one shared RAG pipeline instance.
# The Cross-Encoder model is loaded lazily when retrieval first runs.
RAG_PIPELINE = RAGPipeline()


# Common greetings that do not require document retrieval.
GREETINGS = {
    "hi",
    "hello",
    "hey",
    "hi there",
    "hello there",
    "good morning",
    "good afternoon",
    "good evening",
    "assalam o alaikum",
    "assalamu alaikum",
    "salam",
    "walaikum assalam",
    "السلام علیکم",
    "وعلیکم السلام",
}


def is_greeting(message: str) -> bool:
    """
    Check whether the user message is a simple greeting.
    """

    normalized = re.sub(
        r"[^\w\s]",
        "",
        message.casefold(),
    ).strip()

    normalized = re.sub(r"\s+", " ", normalized)

    return normalized in GREETINGS


async def handle(state: dict) -> dict:
    """
    Process knowledge requests.

    Greetings:
        Use the normal LLM response.

    Bakery document questions:
        Use the complete RAG pipeline.
    """

    user_message = state["user_message"]
    history = state.get("history")

    # Step 1: Handle simple greetings directly.
    if is_greeting(user_message):

        reply = ask_llm(
            KNOWLEDGE_PROMPT,
            user_message,
            history,
        )

        return {"reply": reply}

    # Step 2: Use RAG for knowledge-related questions.
    rag_result = await RAG_PIPELINE.run(
        query=user_message,
        history=history,
    )

    # Step 3: Prefer the answer containing source attribution.
    reply = (
        rag_result.get("formatted_answer")
        or rag_result.get("answer")
    )

    if not isinstance(reply, str) or not reply.strip():
        raise ValueError(
            "RAG pipeline returned an empty or invalid answer."
        )

    # Step 4: Return the answer to LangGraph.
    return {"reply": reply}
