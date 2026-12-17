import math
from unittest.mock import MagicMock

import pytest
from torch import nn

from rag_engine.core.schemas import DocumentChunk, RetrievedChunk
from rag_engine.retrieval.reranker import Reranker


def make_candidate(chunk_id: str, content: str) -> RetrievedChunk:
    chunk = DocumentChunk(
        chunk_id=chunk_id,
        content=content,
        filename="datasheet.pdf",
        page_number=1,
        section_header="Technical Specifications",
        contains_table=False,
    )
    return RetrievedChunk(chunk=chunk)


@pytest.fixture
def candidates():
    return [
        make_candidate("A", "The sensor supports SPI communication."),
        make_candidate("B", "The operating voltage is 3.3V."),
        make_candidate("C", "The device includes a temperature sensor."),
    ]


@pytest.fixture
def mock_model():
    return MagicMock()


def test_reranker_sorts_by_score(candidates, mock_model):
    mock_model.predict.return_value = [1.0, 3.0, 2.0]

    reranker = Reranker(model=mock_model)
    results, is_confident = reranker.rerank(
        "What is the operating voltage?",
        candidates,
    )

    assert [item.chunk.chunk_id for item in results] == ["B", "C", "A"]
    assert is_confident is True


def test_reranker_normalizes_scores(candidates, mock_model):
    mock_model.predict.return_value = [0.0, 1.0, -1.0]

    reranker = Reranker(model=mock_model)
    results, _ = reranker.rerank("test query", candidates)

    scores = {
        item.chunk.chunk_id: item.rerank_score
        for item in results
    }

    assert scores["A"] == pytest.approx(0.5)
    assert scores["B"] == pytest.approx(1 / (1 + math.exp(-1)))
    assert scores["C"] == pytest.approx(1 / (1 + math.exp(1)))


def test_reranker_returns_only_top_n(candidates, mock_model):
    mock_model.predict.return_value = [1.0, 3.0, 2.0]

    reranker = Reranker(model=mock_model, top_n=2)
    results, _ = reranker.rerank("test query", candidates)

    assert len(results) == 2
    assert [item.chunk.chunk_id for item in results] == ["B", "C"]


def test_reranker_confidence_gate_passes(candidates, mock_model):
    mock_model.predict.return_value = [1.0, 2.0, 3.0]

    reranker = Reranker(model=mock_model, threshold=0.35)
    results, is_confident = reranker.rerank("test query", candidates)

    assert results[0].rerank_score == pytest.approx(
        1 / (1 + math.exp(-3.0))
    )
    assert is_confident is True


def test_reranker_confidence_gate_fails(candidates, mock_model):
    mock_model.predict.return_value = [-2.0, -1.0, -3.0]

    reranker = Reranker(model=mock_model, threshold=0.35)
    results, is_confident = reranker.rerank("test query", candidates)

    assert len(results) == 3
    assert is_confident is False


def test_reranker_handles_empty_candidates(mock_model):
    reranker = Reranker(model=mock_model)

    results, is_confident = reranker.rerank("test query", [])

    assert results == []
    assert is_confident is False
    mock_model.predict.assert_not_called()


def test_reranker_passes_query_and_content_to_model(
    candidates,
    mock_model,
):
    mock_model.predict.return_value = [1.0, 2.0, 3.0]

    reranker = Reranker(model=mock_model)
    reranker.rerank("What is the voltage?", candidates)

    mock_model.predict.assert_called_once_with(
        [
            ("What is the voltage?", "The sensor supports SPI communication."),
            ("What is the voltage?", "The operating voltage is 3.3V."),
            ("What is the voltage?", "The device includes a temperature sensor."),
        ]
    )


def test_reranker_rejects_invalid_threshold(mock_model):
    with pytest.raises(ValueError):
        Reranker(model=mock_model, threshold=1.5)


def test_reranker_rejects_invalid_top_n(mock_model):
    with pytest.raises(ValueError):
        Reranker(model=mock_model, top_n=0)


def test_reranker_rejects_wrong_number_of_scores(
    candidates,
    mock_model,
):
    mock_model.predict.return_value = [1.0, 2.0]

    reranker = Reranker(model=mock_model)

    with pytest.raises(ValueError):
        reranker.rerank("test query", candidates)


def test_reranker_constructs_cross_encoder_with_identity_activation(
    monkeypatch,
):
    captured = {}

    class DummyCrossEncoder:
        def __init__(self, model_name, **kwargs):
            captured["model_name"] = model_name
            captured["kwargs"] = kwargs

    monkeypatch.setattr(
        "rag_engine.retrieval.reranker.CrossEncoder",
        DummyCrossEncoder,
    )

    Reranker(model_name="BAAI/bge-reranker-base")

    assert captured["model_name"] == "BAAI/bge-reranker-base"
    assert isinstance(captured["kwargs"].get("activation_fn"), nn.Identity)


def test_reranker_does_not_double_sigmoid_preactivated_model(
    candidates,
    mock_model,
):
    mock_model.activation_fn = nn.Sigmoid()
    mock_model.predict.return_value = [0.001, 0.25, 0.05]

    reranker = Reranker(model=mock_model, threshold=0.35)
    results, is_confident = reranker.rerank("unrelated query", candidates)

    assert results[0].chunk.chunk_id == "B"
    assert results[0].rerank_score == pytest.approx(0.25)
    assert is_confident is False