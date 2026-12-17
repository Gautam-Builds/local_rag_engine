from typing import Literal

from rag_engine.core.config import get_settings
from rag_engine.core.schemas import DocumentChunk, RetrievedChunk
from rag_engine.retrieval.bm25_index import BM25Index
from rag_engine.retrieval.vector_store import DenseVectorStore

RetrievalMode = Literal["dense", "sparse", "hybrid"]


class HybridRetriever:
    """Combine dense and sparse retrieval using Reciprocal Rank Fusion."""

    def __init__(
        self,
        dense_store: DenseVectorStore,
        sparse_index: BM25Index,
        rrf_k: int | None = None,
        w_dense: float | None = None,
        w_sparse: float | None = None,
        candidate_k: int | None = None,
        top_k: int | None = None,
        dense_top_k: int | None = None,
        sparse_top_k: int | None = None,
    ) -> None:
        settings = get_settings()

        resolved_rrf_k = settings.rrf_k if rrf_k is None else rrf_k
        resolved_w_dense = settings.w_dense if w_dense is None else w_dense
        resolved_w_sparse = settings.w_sparse if w_sparse is None else w_sparse
        resolved_top_k = settings.hybrid_top_k if top_k is None else top_k
        resolved_candidate_k = (
            settings.dense_top_k if candidate_k is None else candidate_k
        )
        resolved_dense_top_k = (
            dense_top_k
            if dense_top_k is not None
            else (
                candidate_k
                if candidate_k is not None
                else settings.dense_top_k
            )
        )
        resolved_sparse_top_k = (
            sparse_top_k
            if sparse_top_k is not None
            else (
                candidate_k
                if candidate_k is not None
                else settings.sparse_top_k
            )
        )

        if resolved_rrf_k <= 0:
            raise ValueError("rrf_k must be greater than zero")

        if resolved_w_dense < 0 or resolved_w_sparse < 0:
            raise ValueError("RRF weights cannot be negative")

        if (
            resolved_candidate_k <= 0
            or resolved_top_k <= 0
            or resolved_dense_top_k <= 0
            or resolved_sparse_top_k <= 0
        ):
            raise ValueError("candidate_k and top_k must be positive")

        self.dense_store = dense_store
        self.sparse_index = sparse_index

        self.rrf_k = resolved_rrf_k
        self.w_dense = resolved_w_dense
        self.w_sparse = resolved_w_sparse

        self.candidate_k = resolved_candidate_k
        self.dense_top_k = resolved_dense_top_k
        self.sparse_top_k = resolved_sparse_top_k
        self.top_k = resolved_top_k

    def search(
        self,
        query: str,
        mode: RetrievalMode = "hybrid",
    ) -> list[RetrievedChunk]:
        """Retrieve and rank chunks using dense, sparse, or hybrid retrieval."""

        if mode not in ("dense", "sparse", "hybrid"):
            raise ValueError(f"Unsupported retrieval mode: {mode}")

        dense_results: list[DocumentChunk] = []
        sparse_results: list[DocumentChunk] = []

        # Retrieve from the requested sources.
        if mode in ("dense", "hybrid"):
            dense_results = self.dense_store.search(
                query=query,
                top_k=self.dense_top_k,
            )

        if mode in ("sparse", "hybrid"):
            sparse_results = self.sparse_index.search(
                query=query,
                top_k=self.sparse_top_k,
            )

        # Store chunk information and retrieval provenance.
        candidates: dict[str, RetrievedChunk] = {}

        # Process dense results.
        for rank, chunk in enumerate(dense_results, start=1):
            candidates[chunk.chunk_id] = RetrievedChunk(
                chunk=chunk,
                dense_rank=rank,
                sparse_rank=None,
                rrf_score=self.w_dense / (self.rrf_k + rank),
            )

        # Process sparse results.
        for rank, chunk in enumerate(sparse_results, start=1):
            if chunk.chunk_id in candidates:
                existing = candidates[chunk.chunk_id]

                existing.sparse_rank = rank
                existing.rrf_score += (
                    self.w_sparse / (self.rrf_k + rank)
                )

            else:
                candidates[chunk.chunk_id] = RetrievedChunk(
                    chunk=chunk,
                    dense_rank=None,
                    sparse_rank=rank,
                    rrf_score=(
                        self.w_sparse / (self.rrf_k + rank)
                    ),
                )

        # Sort by descending RRF score.
        ranked_results = sorted(
            candidates.values(),
            key=lambda item: item.rrf_score,
            reverse=True,
        )

        return ranked_results[:self.top_k]