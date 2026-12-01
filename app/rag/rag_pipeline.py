
import logging
from typing import Any

from app.rag.hierarchical_retriever import HierarchicalRetriever
from app.rag.reranker import CrossEncoderReranker
from app.rag.context_builder import ContextBuilder
from app.rag.source_attribution import SourceAttribution
from app.rag.answer_generator import AnswerGenerator


logger = logging.getLogger("bakery_ai.rag_pipeline")


class RAGPipeline:
    """
    Main RAG orchestration pipeline.

    Connects:
    1. Hierarchical Retriever
    2. Cross-Encoder Reranker
    3. Context Builder
    4. Source Attribution
    5. Answer Generator

    Existing component files remain unchanged.
    """

    def __init__(
        self,
        candidate_k: int = 20,
        final_top_k: int = 5,
        max_context_chars: int = 18000,
        max_records: int = 10,
    ):

        if candidate_k < 1:
            raise ValueError("candidate_k must be at least 1.")

        if final_top_k < 1:
            raise ValueError("final_top_k must be at least 1.")

        self.candidate_k = candidate_k
        self.final_top_k = final_top_k

        # 1. Document retrieval
        self.retriever = HierarchicalRetriever()

        # 2. Cross-Encoder reranking
        self.reranker = CrossEncoderReranker()

        # 3. Context construction
        self.context_builder = ContextBuilder(
            max_context_chars=max_context_chars,
            max_records=max_records,
        )

        # 4. LLM answer generation
        self.answer_generator = AnswerGenerator()

        logger.info(
            "RAGPipeline initialized. Candidate K: %s, Final Top K: %s",
            self.candidate_k,
            self.final_top_k,
        )

    @staticmethod
    def _prepare_reranker_records(
        results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Reconstruct searchable text for Cross-Encoder.

        HierarchicalRetriever returns public records without
        searchable_text, so we reconstruct it using metadata.
        """

        prepared_records = []

        for result in results:

            record = dict(result)

            section_path = result.get("section_path") or []

            if isinstance(section_path, list):
                section_text = " > ".join(
                    str(section)
                    for section in section_path
                )
            else:
                section_text = str(section_path)

            searchable_text = " ".join(
                str(value)
                for value in [
                    result.get("document_name", ""),
                    result.get("document_id", ""),
                    section_text,
                    result.get("context_type", ""),
                    result.get("record_type", ""),
                    result.get("recipe_name") or "",
                    result.get("text", ""),
                ]
                if value
            )

            record["searchable_text"] = searchable_text

            prepared_records.append(record)

        return prepared_records

    async def run(
        self,
        query: str,
        history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """
        Execute the complete RAG pipeline.

        Args:
            query:
                User's question.

            history:
                Optional conversation history.

        Returns:
            Generated answer, sources, citations,
            and pipeline execution metadata.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        query = query.strip()

        logger.info("Starting RAG pipeline for query: %s", query)

        try:

            # -------------------------------------------------
            # STEP 1: HIERARCHICAL RETRIEVAL
            # -------------------------------------------------

            logger.info("Step 1: Retrieving candidate records.")

            retrieved_results = self.retriever.search(
                query=query,
                top_k=self.candidate_k,
            )

            retrieved_count = len(retrieved_results)

            logger.info(
                "Retrieved %s candidate records.",
                retrieved_count,
            )

            # -------------------------------------------------
            # STEP 2: CROSS-ENCODER RERANKING
            # -------------------------------------------------

            logger.info("Step 2: Reranking candidate records.")

            reranked_results = []

            if retrieved_results:

                reranker_records = self._prepare_reranker_records(
                    retrieved_results
                )

                reranked_results = self.reranker.rerank(
                    query=query,
                    documents=reranker_records,
                    top_k=self.final_top_k,
                )

            reranked_count = len(reranked_results)

            logger.info(
                "Reranking completed. Final records: %s",
                reranked_count,
            )

            # -------------------------------------------------
            # STEP 3: CONTEXT BUILDING
            # -------------------------------------------------

            logger.info("Step 3: Building LLM context.")

            context_result = self.context_builder.build(
                records=reranked_results,
                query=query,
            )

            logger.info(
                "Context built. Records used: %s, Characters: %s",
                context_result.get("records_used", 0),
                context_result.get("context_characters", 0),
            )

            # -------------------------------------------------
            # STEP 4: SOURCE ATTRIBUTION
            # -------------------------------------------------

            logger.info("Step 4: Registering source references.")

            # Create a fresh instance for each request.
            # This prevents source references from different
            # user requests mixing with one another.

            source_attribution = SourceAttribution()

            source_attribution.register_context(context_result)

            # -------------------------------------------------
            # STEP 5: ANSWER GENERATION
            # -------------------------------------------------

            logger.info("Step 5: Generating grounded answer.")

            answer_result = await self.answer_generator.generate(
                query=query,
                context_result=context_result,
                history=history,
            )

            answer = answer_result["answer"]

            # -------------------------------------------------
            # STEP 6: FORMAT ANSWER WITH SOURCES
            # -------------------------------------------------

            logger.info("Step 6: Formatting answer and citations.")

            formatted_answer = source_attribution.format_answer(
                answer
            )

            citations = source_attribution.get_all_sources()

            # -------------------------------------------------
            # FINAL RESPONSE
            # -------------------------------------------------

            output = {
                "success": answer_result.get("success", True),

                "query": query,

                "answer": answer,

                "formatted_answer": formatted_answer,

                "has_context": answer_result.get(
                    "has_context",
                    False,
                ),

                "sources": context_result.get("sources", []),

                "citations": citations,

                "retrieval": {
                    "retrieved_count": retrieved_count,
                    "reranked_count": reranked_count,
                    "records_used": context_result.get(
                        "records_used",
                        0,
                    ),
                    "context_characters": context_result.get(
                        "context_characters",
                        0,
                    ),
                },
            }

            logger.info("RAG pipeline completed successfully.")

            return output

        except Exception:

            logger.exception(
                "RAG pipeline failed for query: %s",
                query,
            )

            raise
