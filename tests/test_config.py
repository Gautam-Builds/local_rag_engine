from pathlib import Path

import pytest

from rag_engine.core.config import Settings, get_settings


def test_settings_defaults(monkeypatch, tmp_path):
    """Settings should expose the expected repo defaults."""
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()

    settings = get_settings()

    assert settings.chroma_dir == Path("data/chroma")
    assert settings.chroma_collection_name == "document_chunks"
    assert settings.bm25_index_path == Path("data/index/bm25_chunks.json")
    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.embedding_model == "nomic-embed-text"
    assert settings.llm_model == "qwen3:4b"
    assert settings.dense_top_k == 20
    assert settings.sparse_top_k == 20
    assert settings.hybrid_top_k == 20
    assert settings.rrf_k == 60
    assert settings.w_dense == 1.0
    assert settings.w_sparse == 1.0
    assert settings.reranker_model == "BAAI/bge-reranker-base"
    assert settings.rerank_threshold == pytest.approx(0.50)
    assert settings.rerank_top_n == 5
    assert settings.chunk_size == 800
    assert settings.chunk_overlap == 120
    assert settings.max_table_chars == 2500

    get_settings.cache_clear()


def test_settings_env_overrides(monkeypatch, tmp_path):
    """RAG_-prefixed environment variables should override defaults."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAG_CHROMA_DIR", "/tmp/custom_chroma")
    monkeypatch.setenv("RAG_BM25_INDEX_PATH", "/tmp/custom_bm25.json")
    monkeypatch.setenv("RAG_OLLAMA_BASE_URL", "http://127.0.0.1:11435")
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "mxbai-embed-large")
    monkeypatch.setenv("RAG_LLM_MODEL", "llama3.1:8b")
    monkeypatch.setenv("RAG_DENSE_TOP_K", "30")
    monkeypatch.setenv("RAG_SPARSE_TOP_K", "25")
    monkeypatch.setenv("RAG_RRF_K", "40")
    monkeypatch.setenv("RAG_W_DENSE", "1.5")
    monkeypatch.setenv("RAG_W_SPARSE", "0.8")
    monkeypatch.setenv("RAG_RERANK_THRESHOLD", "0.45")
    monkeypatch.setenv("RAG_RERANK_TOP_N", "3")

    get_settings.cache_clear()
    settings = Settings()

    assert settings.chroma_dir == Path("/tmp/custom_chroma")
    assert settings.bm25_index_path == Path("/tmp/custom_bm25.json")
    assert settings.ollama_base_url == "http://127.0.0.1:11435"
    assert settings.embedding_model == "mxbai-embed-large"
    assert settings.llm_model == "llama3.1:8b"
    assert settings.dense_top_k == 30
    assert settings.sparse_top_k == 25
    assert settings.rrf_k == 40
    assert settings.w_dense == pytest.approx(1.5)
    assert settings.w_sparse == pytest.approx(0.8)
    assert settings.rerank_threshold == pytest.approx(0.45)
    assert settings.rerank_top_n == 3

    get_settings.cache_clear()
