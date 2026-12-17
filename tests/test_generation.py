from unittest.mock import MagicMock, patch

import pytest

from rag_engine.core.schemas import (
    DocumentChunk,
    RetrievedChunk,
)
from rag_engine.generation.llm import GroundedGenerator


@pytest.fixture
def candidates():
    chunk = DocumentChunk(
        chunk_id="CHUNK-1",
        content="The device identification register is located at address 0x68.",
        filename="sample_datasheet.pdf",
        page_number=3,
        section_header="Register Map",
        contains_table=False,
    )

    return [
        RetrievedChunk(
            chunk=chunk,
            dense_rank=1,
            sparse_rank=1,
            rrf_score=0.03,
            rerank_score=0.95,
        )
    ]


def test_low_confidence_short_circuits_without_llm(candidates):
    generator = GroundedGenerator()

    with patch("rag_engine.generation.llm.chat") as mock_chat:
        result = generator.generate(
            query="What is the register address?",
            candidates=candidates,
            is_confident=False,
        )

    mock_chat.assert_not_called()
    assert result.refused is True
    assert result.citations == []
    assert result.latency_ms == 0.0
    assert result.top_rerank_score == pytest.approx(0.95)


def test_empty_candidates_refuse_without_llm():
    generator = GroundedGenerator()

    with patch("rag_engine.generation.llm.chat") as mock_chat:
        result = generator.generate(
            query="What is the register address?",
            candidates=[],
            is_confident=True,
        )

    mock_chat.assert_not_called()
    assert result.refused is True
    assert result.citations == []
    assert result.top_rerank_score is None


def test_grounded_generation_returns_valid_response(candidates):
    generator = GroundedGenerator(model="test-model")

    mock_response = MagicMock()
    mock_response.message.content = """
    {
        "answer": "The identification register is located at 0x68 [sample_datasheet.pdf, p. 3].",
        "citations": [
            {
                "filename": "sample_datasheet.pdf",
                "page_number": 3
            }
        ],
        "refused": false
    }
    """

    with patch(
        "rag_engine.generation.llm.chat",
        return_value=mock_response,
    ) as mock_chat:
        result = generator.generate(
            query="What is the identification register address?",
            candidates=candidates,
            is_confident=True,
        )

    assert result.refused is False
    assert len(result.citations) == 1
    assert result.citations[0].filename == "sample_datasheet.pdf"
    assert result.citations[0].page_number == 3
    assert result.citations[0].section_header == "Register Map"
    assert result.top_rerank_score == pytest.approx(0.95)
    assert result.latency_ms >= 0

    call_kwargs = mock_chat.call_args.kwargs
    assert call_kwargs["model"] == "test-model"
    assert call_kwargs["options"]["temperature"] == 0
    assert call_kwargs["format"]["type"] == "object"


def test_generation_rejects_unknown_citation(candidates):
    generator = GroundedGenerator()

    mock_response = MagicMock()
    mock_response.message.content = """
    {
        "answer": "The register is on page 99.",
        "citations": [
            {
                "filename": "invented.pdf",
                "page_number": 99
            }
        ],
        "refused": false
    }
    """

    with patch(
        "rag_engine.generation.llm.chat",
        return_value=mock_response,
    ), pytest.raises(ValueError, match="does not match"):
        generator.generate(
            query="Where is the register?",
            candidates=candidates,
            is_confident=True,
        )


def test_generation_uses_all_candidate_context(candidates):
    generator = GroundedGenerator()

    mock_response = MagicMock()
    mock_response.message.content = """
    {
        "answer": "The register is at 0x68.",
        "citations": [
            {
                "filename": "sample_datasheet.pdf",
                "page_number": 3
            }
        ],
        "refused": false
    }
    """

    with patch(
        "rag_engine.generation.llm.chat",
        return_value=mock_response,
    ) as mock_chat:
        generator.generate(
            query="Where is the register?",
            candidates=candidates,
            is_confident=True,
        )

    user_message = mock_chat.call_args.kwargs["messages"][1]["content"]
    assert "[SOURCE: sample_datasheet.pdf | PAGE: 3 | SECTION: Register Map]" in user_message
    assert "address 0x68" in user_message