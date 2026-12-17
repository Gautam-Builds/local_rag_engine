from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction

from rag_engine.core.config import get_settings
from rag_engine.core.schemas import DocumentChunk


class DenseVectorStore:
    """Persistent dense vector store backed by ChromaDB and Ollama."""

    def __init__(
        self,
        path: str | Path | None = None,
        collection_name: str | None = None,
        ollama_base_url: str | None = None,
        embedding_model: str | None = None,
    ) -> None:
        settings = get_settings()
        resolved_path = str(path if path is not None else settings.chroma_dir)
        resolved_collection = (
            collection_name
            if collection_name is not None
            else settings.chroma_collection_name
        )
        resolved_url = (
            ollama_base_url
            if ollama_base_url is not None
            else settings.ollama_base_url
        )
        resolved_model = (
            embedding_model
            if embedding_model is not None
            else settings.embedding_model
        )

        self.client = chromadb.PersistentClient(path=resolved_path)

        self.embedding_function = OllamaEmbeddingFunction(
            url=resolved_url,
            model_name=resolved_model,
        )

        self.collection = self.client.get_or_create_collection(
            name=resolved_collection,
            embedding_function=self.embedding_function,
        )

    def add_chunks(self, chunks: list[DocumentChunk]) -> None:
        """Insert or update document chunks using their unique IDs."""

        if not chunks:
            return

        self.collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.content for c in chunks],
            metadatas=[
                {
                    "filename": c.filename or "",
                    "page_number": c.page_number if c.page_number is not None else 0,
                    "section_header": c.section_header or "",
                    "contains_table": c.contains_table,
                }
                for c in chunks
            ],
        )

    def search(
        self,
        query: str,
        top_k: int = 20,
    ) -> list[DocumentChunk]:
        """Retrieve the top-k most relevant chunks in ranked order."""

        if top_k <= 0:
            return []

        results = self.collection.query(
            query_texts=[query],
            n_results=top_k,
            include=["documents", "metadatas"],
        )

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        ids = results["ids"][0]

        chunks = []

        for chunk_id, content, metadata in zip(
            ids,
            documents,
            metadatas,
        ):
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    content=content,
                    filename=metadata["filename"],
                    page_number=metadata["page_number"],
                    section_header=metadata["section_header"],
                    contains_table=metadata["contains_table"],
                )
            )

        return chunks