from unittest.mock import MagicMock

import pytest

from rag_engine.core.schemas import DocumentChunk, RetrievedChunk
from rag_engine.retrieval.hybrid import HybridRetriever


@pytest.fixture
def sample_chunks():
    return {
        "A": DocumentChunk(
            chunk_id="A",
            content="ESP32-S3 microcontroller documentation",
            filename="esp32.pdf",
            page_number=1,
            section_header="Introduction",
            contains_table=False,
        ),
        "B": DocumentChunk(
            chunk_id="B",
            content="BMI270 register documentation",
            filename="bmi270.pdf",
            page_number=2,
            section_header="Registers",
            contains_table=True,
        ),
        "C": DocumentChunk(
            chunk_id="C",
            content="I2C communication protocol",
            filename="i2c.pdf",
            page_number=3,
            section_header="Communication",
            contains_table=False,
        ),
        "D": DocumentChunk(
            chunk_id="D",
            content="SPI communication protocol",
            filename="spi.pdf",
            page_number=4,
            section_header="Communication",
            contains_table=False,
        ),
    }


@pytest.fixture
def mock_stores():
    dense_store = MagicMock()
    sparse_index = MagicMock()

    return dense_store, sparse_index


@pytest.fixture
def retriever(mock_stores):
    dense_store, sparse_index = mock_stores

    return HybridRetriever(
        dense_store=dense_store,
        sparse_index=sparse_index,
    )


# ---------------------------------------------------------
# Initialization tests
# ---------------------------------------------------------


def test_initialization(mock_stores):
    dense_store, sparse_index = mock_stores

    retriever = HybridRetriever(
        dense_store=dense_store,
        sparse_index=sparse_index,
    )

    assert retriever.rrf_k == 60
    assert retriever.w_dense == 1.0
    assert retriever.w_sparse == 1.0
    assert retriever.candidate_k == 20
    assert retriever.top_k == 20


def test_custom_configuration(mock_stores):
    dense_store, sparse_index = mock_stores

    retriever = HybridRetriever(
        dense_store=dense_store,
        sparse_index=sparse_index,
        rrf_k=40,
        w_dense=1.5,
        w_sparse=2.0,
        candidate_k=30,
        top_k=10,
    )

    assert retriever.rrf_k == 40
    assert retriever.w_dense == 1.5
    assert retriever.w_sparse == 2.0
    assert retriever.candidate_k == 30
    assert retriever.top_k == 10


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rrf_k": 0},
        {"rrf_k": -1},
        {"w_dense": -1.0},
        {"w_sparse": -1.0},
        {"candidate_k": 0},
        {"top_k": 0},
    ],
)
def test_invalid_configuration(mock_stores, kwargs):
    dense_store, sparse_index = mock_stores

    with pytest.raises(ValueError):
        HybridRetriever(
            dense_store=dense_store,
            sparse_index=sparse_index,
            **kwargs,
        )


# ---------------------------------------------------------
# Dense-only retrieval tests
# ---------------------------------------------------------


def test_dense_only_retrieval(
    retriever,
    mock_stores,
    sample_chunks,
):
    dense_store, sparse_index = mock_stores

    dense_store.search.return_value = [
        sample_chunks["A"],
        sample_chunks["B"],
    ]

    results = retriever.search(
        "ESP32-S3",
        mode="dense",
    )

    assert len(results) == 2

    assert results[0].chunk.chunk_id == "A"
    assert results[1].chunk.chunk_id == "B"

    assert results[0].dense_rank == 1
    assert results[1].dense_rank == 2

    assert results[0].sparse_rank is None
    assert results[1].sparse_rank is None

    assert results[0].rrf_score == pytest.approx(1 / 61)
    assert results[1].rrf_score == pytest.approx(1 / 62)

    dense_store.search.assert_called_once_with(
        query="ESP32-S3",
        top_k=20,
    )

    sparse_index.search.assert_not_called()


# ---------------------------------------------------------
# Sparse-only retrieval tests
# ---------------------------------------------------------


def test_sparse_only_retrieval(
    retriever,
    mock_stores,
    sample_chunks,
):
    dense_store, sparse_index = mock_stores

    sparse_index.search.return_value = [
        sample_chunks["B"],
        sample_chunks["C"],
    ]

    results = retriever.search(
        "BMI270",
        mode="sparse",
    )

    assert len(results) == 2

    assert results[0].chunk.chunk_id == "B"
    assert results[1].chunk.chunk_id == "C"

    assert results[0].dense_rank is None
    assert results[1].dense_rank is None

    assert results[0].sparse_rank == 1
    assert results[1].sparse_rank == 2

    assert results[0].rrf_score == pytest.approx(1 / 61)
    assert results[1].rrf_score == pytest.approx(1 / 62)

    dense_store.search.assert_not_called()

    sparse_index.search.assert_called_once_with(
        query="BMI270",
        top_k=20,
    )


# ---------------------------------------------------------
# Hybrid retrieval tests
# ---------------------------------------------------------


def test_hybrid_retrieval(
    retriever,
    mock_stores,
    sample_chunks,
):
    """Both stores should contribute to hybrid retrieval."""

    dense_store, sparse_index = mock_stores

    dense_store.search.return_value = [
        sample_chunks["A"],
        sample_chunks["B"],
        sample_chunks["C"],
    ]

    sparse_index.search.return_value = [
        sample_chunks["B"],
        sample_chunks["D"],
        sample_chunks["A"],
    ]

    results = retriever.search(
        "ESP32 BMI270",
        mode="hybrid",
    )

    assert len(results) == 4

    assert dense_store.search.called
    assert sparse_index.search.called


def test_rrf_score_calculation(
    retriever,
    mock_stores,
    sample_chunks,
):
    """Verify exact RRF scores."""

    dense_store, sparse_index = mock_stores

    dense_store.search.return_value = [
        sample_chunks["A"],
        sample_chunks["B"],
        sample_chunks["C"],
    ]

    sparse_index.search.return_value = [
        sample_chunks["B"],
        sample_chunks["D"],
        sample_chunks["A"],
    ]

    results = retriever.search(
        "test query",
        mode="hybrid",
    )

    scores = {
        result.chunk.chunk_id: result.rrf_score
        for result in results
    }

    assert scores["A"] == pytest.approx(
        (1 / 61) + (1 / 63)
    )

    assert scores["B"] == pytest.approx(
        (1 / 62) + (1 / 61)
    )

    assert scores["C"] == pytest.approx(1 / 63)

    assert scores["D"] == pytest.approx(1 / 62)


def test_hybrid_ranking_order(
    retriever,
    mock_stores,
    sample_chunks,
):
    """Chunks should be sorted by descending RRF score."""

    dense_store, sparse_index = mock_stores

    dense_store.search.return_value = [
        sample_chunks["A"],
        sample_chunks["B"],
        sample_chunks["C"],
    ]

    sparse_index.search.return_value = [
        sample_chunks["B"],
        sample_chunks["D"],
        sample_chunks["A"],
    ]

    results = retriever.search(
        "test query",
        mode="hybrid",
    )

    assert [
        result.chunk.chunk_id for result in results
    ] == ["B", "A", "D", "C"]


def test_hybrid_deduplicates_chunks(
    retriever,
    mock_stores,
    sample_chunks,
):
    """Chunks appearing in both stores should appear once."""

    dense_store, sparse_index = mock_stores

    dense_store.search.return_value = [
        sample_chunks["A"],
        sample_chunks["B"],
    ]

    sparse_index.search.return_value = [
        sample_chunks["B"],
        sample_chunks["A"],
    ]

    results = retriever.search(
        "test query",
        mode="hybrid",
    )

    chunk_ids = [
        result.chunk.chunk_id for result in results
    ]

    assert len(chunk_ids) == 2
    assert len(set(chunk_ids)) == 2


def test_hybrid_populates_retrieval_ranks(
    retriever,
    mock_stores,
    sample_chunks,
):
    """Dense and sparse ranks should be preserved."""

    dense_store, sparse_index = mock_stores

    dense_store.search.return_value = [
        sample_chunks["A"],
        sample_chunks["B"],
    ]

    sparse_index.search.return_value = [
        sample_chunks["B"],
        sample_chunks["A"],
    ]

    results = retriever.search(
        "test query",
        mode="hybrid",
    )

    by_id = {
        result.chunk.chunk_id: result
        for result in results
    }

    assert by_id["A"].dense_rank == 1
    assert by_id["A"].sparse_rank == 2

    assert by_id["B"].dense_rank == 2
    assert by_id["B"].sparse_rank == 1


def test_hybrid_unique_chunk_has_missing_rank(
    retriever,
    mock_stores,
    sample_chunks,
):
    """A chunk found in only one store should have a None rank."""

    dense_store, sparse_index = mock_stores

    dense_store.search.return_value = [
        sample_chunks["A"],
    ]

    sparse_index.search.return_value = [
        sample_chunks["B"],
    ]

    results = retriever.search(
        "test query",
        mode="hybrid",
    )

    by_id = {
        result.chunk.chunk_id: result
        for result in results
    }

    assert by_id["A"].dense_rank == 1
    assert by_id["A"].sparse_rank is None

    assert by_id["B"].dense_rank is None
    assert by_id["B"].sparse_rank == 1


# ---------------------------------------------------------
# Configurable RRF weights
# ---------------------------------------------------------


def test_custom_rrf_weights(
    mock_stores,
    sample_chunks,
):
    """Dense and sparse weights should affect fusion scores."""

    dense_store, sparse_index = mock_stores

    dense_store.search.return_value = [
        sample_chunks["A"],
    ]

    sparse_index.search.return_value = [
        sample_chunks["B"],
    ]

    retriever = HybridRetriever(
        dense_store=dense_store,
        sparse_index=sparse_index,
        w_dense=2.0,
        w_sparse=1.0,
    )

    results = retriever.search(
        "test query",
        mode="hybrid",
    )

    by_id = {
        result.chunk.chunk_id: result
        for result in results
    }

    assert by_id["A"].rrf_score == pytest.approx(2 / 61)
    assert by_id["B"].rrf_score == pytest.approx(1 / 61)


def test_zero_weight(
    mock_stores,
    sample_chunks,
):
    """Zero-weight retrieval source should contribute no score."""

    dense_store, sparse_index = mock_stores

    dense_store.search.return_value = [
        sample_chunks["A"],
    ]

    sparse_index.search.return_value = [
        sample_chunks["B"],
    ]

    retriever = HybridRetriever(
        dense_store=dense_store,
        sparse_index=sparse_index,
        w_dense=0.0,
        w_sparse=1.0,
    )

    results = retriever.search(
        "test query",
        mode="hybrid",
    )

    by_id = {
        result.chunk.chunk_id: result
        for result in results
    }

    assert by_id["A"].rrf_score == 0.0
    assert by_id["B"].rrf_score == pytest.approx(1 / 61)


# ---------------------------------------------------------
# Result limiting tests
# ---------------------------------------------------------


def test_candidate_k_configuration(
    mock_stores,
    sample_chunks,
):
    dense_store, sparse_index = mock_stores

    retriever = HybridRetriever(
        dense_store=dense_store,
        sparse_index=sparse_index,
        candidate_k=10,
    )

    retriever.search("test query", mode="hybrid")

    dense_store.search.assert_called_once_with(
        query="test query",
        top_k=10,
    )

    sparse_index.search.assert_called_once_with(
        query="test query",
        top_k=10,
    )


def test_top_k_limit(
    mock_stores,
    sample_chunks,
):
    dense_store, sparse_index = mock_stores

    dense_store.search.return_value = [
        sample_chunks["A"],
        sample_chunks["B"],
        sample_chunks["C"],
        sample_chunks["D"],
    ]

    sparse_index.search.return_value = []

    retriever = HybridRetriever(
        dense_store=dense_store,
        sparse_index=sparse_index,
        top_k=2,
    )

    results = retriever.search(
        "test query",
        mode="dense",
    )

    assert len(results) == 2


# ---------------------------------------------------------
# Edge cases
# ---------------------------------------------------------


def test_invalid_retrieval_mode(
    retriever,
):
    with pytest.raises(ValueError):
        retriever.search(
            "test query",
            mode="invalid",
        )


@pytest.mark.parametrize(
    "mode",
    ["dense", "sparse", "hybrid"],
)
def test_empty_retrieval_results(
    retriever,
    mock_stores,
    mode,
):
    dense_store, sparse_index = mock_stores

    dense_store.search.return_value = []
    sparse_index.search.return_value = []

    results = retriever.search(
        "test query",
        mode=mode,
    )

    assert results == []


def test_results_are_retrieved_chunks(
    retriever,
    mock_stores,
    sample_chunks,
):
    dense_store, sparse_index = mock_stores

    dense_store.search.return_value = [
        sample_chunks["A"],
    ]

    sparse_index.search.return_value = []

    results = retriever.search(
        "ESP32-S3",
        mode="dense",
    )

    assert all(
        isinstance(result, RetrievedChunk)
        for result in results
    )


def test_rerank_score_initially_none(
    retriever,
    mock_stores,
    sample_chunks,
):
    """Reranking score should remain unset before reranking."""

    dense_store, sparse_index = mock_stores

    dense_store.search.return_value = [
        sample_chunks["A"],
    ]

    sparse_index.search.return_value = []

    results = retriever.search(
        "ESP32-S3",
        mode="dense",
    )

    assert results[0].rerank_score is None