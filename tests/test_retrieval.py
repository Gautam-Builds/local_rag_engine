from unittest.mock import MagicMock

import pytest

from rag_engine.core.schemas import DocumentChunk
from rag_engine.retrieval.bm25_index import BM25Index, tokenize_technical
from rag_engine.retrieval.hybrid import HybridRetriever
from rag_engine.retrieval.reranker import Reranker


def make_chunk(chunk_id: str, content: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        content=content,
        filename="sample_datasheet.pdf",
        page_number=1,
        section_header="Technical Specifications",
        contains_table=False,
    )


def test_technical_tokenizer_preserves_identifiers():
    tokens = tokenize_technical(
        "Read register 0x68 on ESP32-S3 via I2C_0"
    )

    assert "0x68" in tokens
    assert "esp32-s3" in tokens
    assert "i2c_0" in tokens


def test_rrf_fusion_ranks_chunk_appearing_in_both_lists_higher():
    chunk_a = make_chunk("A", "Register address 0x68")
    chunk_b = make_chunk("B", "ESP32-S3 technical details")
    chunk_c = make_chunk("C", "I2C communication details")

    dense_store = MagicMock()
    sparse_index = MagicMock()

    # A appears at rank 2 in both lists.
    # B appears at rank 1 in the dense list only.
    dense_store.search.return_value = [chunk_b, chunk_a]
    sparse_index.search.return_value = [chunk_c, chunk_a]

    retriever = HybridRetriever(
        dense_store=dense_store,
        sparse_index=sparse_index,
        rrf_k=60,
        w_dense=1.0,
        w_sparse=1.0,
        candidate_k=20,
        top_k=20,
    )

    results = retriever.search("register address", mode="hybrid")
    results_by_id = {
        item.chunk.chunk_id: item
        for item in results
    }

    assert results[0].chunk.chunk_id == "A"
    assert results_by_id["A"].dense_rank == 2
    assert results_by_id["A"].sparse_rank == 2

    expected_a_score = (1 / 62) + (1 / 62)
    expected_b_score = 1 / 61

    assert results_by_id["A"].rrf_score == pytest.approx(expected_a_score)
    assert results_by_id["B"].rrf_score == pytest.approx(expected_b_score)
    assert results_by_id["A"].rrf_score > results_by_id["B"].rrf_score


def test_exact_identifier_retrieval_end_to_end(tmp_path, monkeypatch):
    # Keep the BM25 persistence file inside pytest's temporary directory.
    monkeypatch.chdir(tmp_path)

    chunks = [
        make_chunk(
            "CHUNK-1",
            "The device communicates with the host using an I2C interface.",
        ),
        make_chunk(
            "CHUNK-2",
            "The ESP32-S3 is supported by the reference application.",
        ),
        make_chunk(
            "CHUNK-3",
            "The device identification register is located at address 0x68.",
        ),
        make_chunk(
            "CHUNK-4",
            "The recommended operating voltage is 3.3 volts.",
        ),
    ]

    sparse_index = BM25Index()
    sparse_index.add_chunks(chunks)

    assert "0x68" in tokenize_technical("0x68")

    bm25_results = sparse_index.search("0x68", top_k=20)

    assert bm25_results, "BM25 failed to retrieve the chunk containing 0x68"
    assert bm25_results[0].chunk_id == "CHUNK-3"

    # This test focuses on exact-token sparse retrieval and hybrid integration.
    # Dense retrieval is mocked so the test doesn't require Ollama.
    dense_store = MagicMock()
    dense_store.search.return_value = []

    retriever = HybridRetriever(
        dense_store=dense_store,
        sparse_index=sparse_index,
        candidate_k=20,
        top_k=20,
    )

    results = retriever.search("0x68", mode="sparse")

    assert results
    retrieved_ids = [item.chunk.chunk_id for item in results[:5]]
    assert "CHUNK-3" in retrieved_ids


def test_out_of_domain_query_fails_confidence_gate():
    candidate = make_chunk(
        "CHUNK-1",
        "The device identification register is located at address 0x68.",
    )

    retrieved_candidate = MagicMock()
    retrieved_candidate.chunk = candidate
    retrieved_candidate.rerank_score = None

    # Simulate a low BGE relevance score for an unrelated query.
    mock_model = MagicMock()
    mock_model.predict.return_value = [-3.0]

    reranker = Reranker(
        model=mock_model,
        threshold=0.35,
        top_n=5,
    )

    results, is_confident = reranker.rerank(
        "What is the recipe for chocolate cake?",
        [retrieved_candidate],
    )

    assert results
    assert results[0].rerank_score < 0.35
    assert is_confident is False
