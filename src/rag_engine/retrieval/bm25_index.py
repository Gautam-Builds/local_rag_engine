import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from rag_engine.core.config import get_settings
from rag_engine.core.schemas import DocumentChunk

TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")


def tokenize_technical(text: str) -> list[str]:
    """Tokenize technical text while preserving engineering identifiers."""

    return TOKEN_PATTERN.findall(text.lower())


class BM25Index:
    """Persistent sparse retrieval index using BM25Okapi."""

    def __init__(
        self,
        index_path: str | Path | None = None,
    ) -> None:
        settings = get_settings()
        resolved_path = (
            index_path if index_path is not None else settings.bm25_index_path
        )
        self.index_path = Path(resolved_path)
        self.chunks: list[DocumentChunk] = []
        self.bm25: BM25Okapi | None = None

        self._load()

    def _build_index(self) -> None:
        """Build the in-memory BM25 index from stored chunks."""

        if not self.chunks:
            self.bm25 = None
            return

        tokenized_corpus = [
            tokenize_technical(chunk.content)
            for chunk in self.chunks
        ]

        self.bm25 = BM25Okapi(tokenized_corpus)

    def _persist(self) -> None:
        """Persist document chunks as human-readable JSON."""

        self.index_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        data = [
            chunk.model_dump(mode="json")
            for chunk in self.chunks
        ]

        # Write atomically to avoid partially written index files.
        temp_path = self.index_path.with_suffix(
            self.index_path.suffix + ".tmp"
        )

        temp_path.write_text(
            json.dumps(data, indent=2),
            encoding="utf-8",
        )

        temp_path.replace(self.index_path)

    def _load(self) -> None:
        """Load persisted chunks and rebuild the BM25 index."""

        if not self.index_path.exists():
            self.chunks = []
            self.bm25 = None
            return

        data = json.loads(
            self.index_path.read_text(encoding="utf-8")
        )

        self.chunks = [
            DocumentChunk.model_validate(item)
            for item in data
        ]

        self._build_index()

    def add_chunks(
        self,
        chunks: list[DocumentChunk],
    ) -> None:
        """Add or update chunks and rebuild the sparse index."""

        if not chunks:
            return

        # Preserve insertion order while preventing duplicate IDs.
        chunk_map = {
            chunk.chunk_id: chunk
            for chunk in self.chunks
        }

        for chunk in chunks:
            chunk_map[chunk.chunk_id] = chunk

        self.chunks = list(chunk_map.values())

        self._build_index()
        self._persist()

    def search(
        self,
        query: str,
        top_k: int = 20,
    ) -> list[DocumentChunk]:
        """Retrieve the top-k relevant chunks using BM25."""

        if top_k <= 0 or self.bm25 is None:
            return []

        query_tokens = tokenize_technical(query)

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        ranked_results = sorted(
            enumerate(scores),
            key=lambda item: item[1],
            reverse=True,
        )

        results = []

        for index, score in ranked_results:
            # Ignore zero and negative relevance scores.
            if score <= 0:
                continue

            results.append(self.chunks[index])

            if len(results) >= top_k:
                break

        return results