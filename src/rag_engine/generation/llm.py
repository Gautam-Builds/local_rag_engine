from time import perf_counter

from ollama import Client, chat

from rag_engine.core.config import get_settings
from rag_engine.core.schemas import (
    Citation,
    LLMAnswerSchema,
    QueryResponse,
    RetrievedChunk,
)

SYSTEM_PROMPT = """
You are a technical assistant that answers questions using datasheet
excerpts supplied by the user.

Follow these rules strictly:

1. Answer only using information explicitly present in the supplied context.
2. Do not use outside knowledge, assumptions, or invented specifications.
3. Cite every factual claim using this exact format:
   [filename, p. N]
4. Use only the supplied source filenames and page numbers.
5. If the context does not directly answer the question, set refused to true.
6. If you refuse, explain briefly that the supplied documents do not contain
   sufficient evidence.
7. Do not invent citations.
8. Return only data matching the requested JSON schema.
"""


class GroundedGenerator:
    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
    ) -> None:
        settings = get_settings()
        self.model = model if model is not None else settings.llm_model
        self.base_url = (
            base_url if base_url is not None else settings.ollama_base_url
        )

    @staticmethod
    def _format_context(
        candidates: list[RetrievedChunk],
    ) -> str:
        formatted_chunks = []

        for item in candidates:
            chunk = item.chunk

            section = chunk.section_header or "Not specified"

            formatted_chunks.append(
                f"[SOURCE: {chunk.filename} | "
                f"PAGE: {chunk.page_number} | "
                f"SECTION: {section}]\n"
                f"{chunk.content}"
            )

        return "\n\n---\n\n".join(formatted_chunks)

    def generate(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        is_confident: bool,
    ) -> QueryResponse:
        # Start timing before the confidence check.
        # Low-confidence requests never call Ollama.
        start_time = perf_counter()

        top_score = (
            candidates[0].rerank_score
            if candidates
            else None
        )

        if not is_confident or not candidates:
            return QueryResponse(
                answer=(
                    "Insufficient evidence in indexed documents "
                    "to answer this query."
                ),
                citations=[],
                refused=True,
                top_rerank_score=top_score,
                latency_ms=0.0,
            )

        context = self._format_context(candidates)

        user_prompt = f"""
Answer the following question using only the supplied context.

QUESTION:
{query}

CONTEXT:
{context}

Remember:
- Cite every factual claim using [filename, p. N].
- Only cite sources present in the context.
- If the context does not directly answer the question, refuse.
"""

        chat_fn = (
            chat
            if self.base_url == "http://localhost:11434"
            else Client(host=self.base_url).chat
        )
        response = chat_fn(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            format=LLMAnswerSchema.model_json_schema(),
            options={"temperature": 0},
        )

        parsed = LLMAnswerSchema.model_validate_json(
            response.message.content
        )

        # Validate that the LLM only cites supplied chunks.
        source_sections = {
            (item.chunk.filename, item.chunk.page_number):
            item.chunk.section_header
            for item in candidates
        }

        validated_citations = []

        for citation in parsed.citations:
            citation_key = (
                citation.filename,
                citation.page_number,
            )

            if citation_key not in source_sections:
                raise ValueError(
                    "LLM returned a citation that does not match "
                    "any supplied source chunk: "
                    f"{citation.filename}, page {citation.page_number}"
                )

            validated_citations.append(
                Citation(
                    filename=citation.filename,
                    page_number=citation.page_number,
                    section_header=source_sections[citation_key],
                )
            )
       
        latency_ms = (perf_counter() - start_time) * 1000

        return QueryResponse(
            answer=parsed.answer,
            citations=validated_citations,
            refused=parsed.refused,
            top_rerank_score=top_score,
            latency_ms=latency_ms,
        )