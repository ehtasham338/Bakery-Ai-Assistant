
"""
Answer Generator for Bakery AI RAG System.

Responsibilities:
1. Accept user questions.
2. Receive context from Context Builder.
3. Send grounded prompts to the existing Groq LLM gateway.
4. Generate answers using retrieved PDF information.
5. Prevent unsupported or invented answers.
6. Preserve source metadata.
7. Support conversation history.
8. Handle empty context and invalid responses.
"""

from __future__ import annotations

import inspect
import logging
from typing import Any

from app.gateway.llm_client import ask_llm


logger = logging.getLogger(__name__)


class AnswerGenerator:
    """
    Generates grounded answers using the existing LLM gateway.
    """

    SYSTEM_PROMPT = """
You are the AI assistant for a Bakery Management System.

Your primary responsibility is to answer user questions
using the provided retrieved document context.

STRICT RULES:

1. Use the provided context as the primary source of truth.

2. Never invent:
   - Product prices
   - Ingredients
   - Allergens
   - Stock quantities
   - Business policies
   - Purchase approval rules
   - Any other business information

3. If the answer is not available in the provided context,
   clearly tell the user that the information is not available
   in the provided documents.

4. Do not use your general knowledge to invent bakery-specific
   business information.

5. Preserve exact values, quantities, product names and prices
   from the provided context.

6. For recipe questions, include the relevant ingredients
   and quantities available in the context.

7. For allergen questions, report only the allergens supported
   by the provided context.

8. For price questions, include the product size or weight
   whenever available.

9. If the context contains source markers such as [SOURCE 1],
   use those markers to identify supporting information.
   Do not invent source numbers.

10. If multiple records provide relevant information,
    combine them carefully without repeating information.

11. Respond in the same language and style as the user.
    Support English, Urdu and Roman Urdu.

12. Keep answers clear, useful and easy to understand.

13. Never claim that document information represents
    live inventory or real-time database information.

14. If information is contradictory or ambiguous,
    explain that instead of guessing.

Your goal is to provide accurate, context-grounded answers.
"""

    def __init__(self) -> None:
        """
        Initializes the Answer Generator.
        Uses the existing configured LLM gateway.
        """

        logger.info("AnswerGenerator initialized.")

    # ---------------------------------------------------------
    # 1. VALIDATE INPUT
    # ---------------------------------------------------------

    @staticmethod
    def _validate_query(query: str) -> str:
        """
        Validates and normalizes the user question.
        """

        if not isinstance(query, str):
            raise TypeError("query must be a string.")

        query = query.strip()

        if not query:
            raise ValueError("query cannot be empty.")

        return query

    # ---------------------------------------------------------
    # 2. EXTRACT CONTEXT
    # ---------------------------------------------------------

    @staticmethod
    def _extract_context(
        context_result: dict[str, Any],
    ) -> tuple[str, list[dict[str, Any]]]:
        """
        Extracts formatted context and source metadata
        from ContextBuilder output.
        """

        if not isinstance(context_result, dict):
            raise TypeError(
                "context_result must be a dictionary."
            )

        context = context_result.get("context", "")

        if not isinstance(context, str):
            raise TypeError(
                "Context Builder context must be a string."
            )

        sources = context_result.get("sources", [])

        if not isinstance(sources, list):
            raise TypeError(
                "Context Builder sources must be a list."
            )

        return context.strip(), sources

    # ---------------------------------------------------------
    # 3. BUILD USER MESSAGE
    # ---------------------------------------------------------

    @staticmethod
    def _build_user_message(
        query: str,
        context: str,
    ) -> str:
        """
        Combines the original question and retrieved context.
        """

        return f"""
USER QUESTION:
{query}

RETRIEVED DOCUMENT CONTEXT:
----------------------------------------
{context}
----------------------------------------

INSTRUCTIONS:

Answer the user's question using the retrieved document
context above.

Do not invent missing information.

If the context does not contain the answer, clearly say
that the information is not available in the provided
documents.

Preserve exact product names, prices and quantities.

When relevant, identify supporting source markers such
as [SOURCE 1] from the provided context.
"""

    # ---------------------------------------------------------
    # 4. GENERATE ANSWER
    # ---------------------------------------------------------

    async def generate(
        self,
        query: str,
        context_result: dict[str, Any],
        history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """
        Generates an answer using the existing Groq LLM gateway.

        Args:
            query:
                Original user question.

            context_result:
                Output returned by ContextBuilder.build().

            history:
                Optional conversation history.

        Returns:
            Structured answer containing:
                - query
                - answer
                - sources
                - has_context
                - success
        """

        query = self._validate_query(query)

        context, sources = self._extract_context(
            context_result
        )

        # -----------------------------------------------------
        # Handle empty context
        # -----------------------------------------------------

        if not context:

            logger.warning(
                "Answer generation skipped because context is empty."
            )

            return {
                "query": query,
                "answer": (
                    "I could not find relevant information "
                    "in the available documents."
                ),
                "sources": [],
                "has_context": False,
                "success": True,
            }

        # -----------------------------------------------------
        # Prepare conversation history
        # -----------------------------------------------------

        if history is None:
            history = []

        if not isinstance(history, list):
            raise TypeError(
                "history must be a list of messages."
            )

        # -----------------------------------------------------
        # Build LLM input
        # -----------------------------------------------------

        user_message = self._build_user_message(
            query=query,
            context=context,
        )

        logger.info(
            "Generating answer | Query length: %s | "
            "Context length: %s | Sources: %s",
            len(query),
            len(context),
            len(sources),
        )

        try:

            # Use the existing project LLM gateway.
            # It already handles the configured Groq model.

            response = ask_llm(
                self.SYSTEM_PROMPT,
                user_message,
                history,
            )

            # Support both synchronous and asynchronous
            # implementations of ask_llm.

            if inspect.isawaitable(response):
                response = await response

            if not isinstance(response, str):
                raise TypeError(
                    "LLM gateway must return a string response."
                )

            answer = response.strip()

            if not answer:
                raise ValueError(
                    "LLM returned an empty answer."
                )

            logger.info(
                "Answer generated successfully."
            )

            return {
                "query": query,
                "answer": answer,
                "sources": sources,
                "has_context": True,
                "success": True,
            }

        except Exception:

            logger.exception(
                "Answer generation failed."
            )

            raise
