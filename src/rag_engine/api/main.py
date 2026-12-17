import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from rag_engine.core.config import get_settings
from rag_engine.core.schemas import QueryResponse
from rag_engine.generation.llm import GroundedGenerator
from rag_engine.ingestion.chunker import MarkdownChunker
from rag_engine.ingestion.pymupdf_parser import PyMuPDFParser
from rag_engine.retrieval.bm25_index import BM25Index
from rag_engine.retrieval.hybrid import HybridRetriever
from rag_engine.retrieval.reranker import Reranker
from rag_engine.retrieval.vector_store import DenseVectorStore

# Project root: local-rag-engine/
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize persistent retrieval and generation components once."""
    settings = get_settings()

    chroma_dir = _resolve_path(settings.chroma_dir)
    bm25_path = _resolve_path(settings.bm25_index_path)

    chroma_dir.mkdir(parents=True, exist_ok=True)
    bm25_path.parent.mkdir(parents=True, exist_ok=True)

    print("Loading dense vector store...")

    dense_store = DenseVectorStore(
        path=chroma_dir,
        collection_name=settings.chroma_collection_name,
        ollama_base_url=settings.ollama_base_url,
        embedding_model=settings.embedding_model,
    )

    print("Loading BM25 index...")

    sparse_index = BM25Index(
        index_path=bm25_path,
    )

    print("Initializing hybrid retriever...")

    retriever = HybridRetriever(
        dense_store=dense_store,
        sparse_index=sparse_index,
        rrf_k=settings.rrf_k,
        w_dense=settings.w_dense,
        w_sparse=settings.w_sparse,
        dense_top_k=settings.dense_top_k,
        sparse_top_k=settings.sparse_top_k,
        top_k=settings.hybrid_top_k,
    )

    print("Loading BGE reranker...")

    reranker = Reranker(
        model_name=settings.reranker_model,
        threshold=settings.rerank_threshold,
        top_n=settings.rerank_top_n,
    )

    print("Initializing grounded generator...")

    generator = GroundedGenerator(
        model=settings.llm_model,
        base_url=settings.ollama_base_url,
    )

    app.state.dense_store = dense_store
    app.state.sparse_index = sparse_index
    app.state.retriever = retriever
    app.state.reranker = reranker
    app.state.generator = generator
    app.state.chunker = MarkdownChunker(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        max_table_chars=settings.max_table_chars,
    )

    print("RAG engine is ready.")

    yield

    print("Shutting down RAG engine...")


app = FastAPI(
    title="Local RAG Engine",
    description="A local retrieval-augmented generation API for technical PDFs.",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------

class QueryRequest(BaseModel):
    query: str = Field(min_length=1)
    mode: Literal["dense", "sparse", "hybrid"] = "hybrid"
    use_reranker: bool = True


# ---------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------

@app.get("/health")
def health():
    """Return API status and indexed chunk count."""

    try:
        indexed_chunks = app.state.dense_store.collection.count()

        return {
            "status": "ok",
            "indexed_chunks": indexed_chunks,
            "llm_model": app.state.generator.model,
        }

    except AttributeError:
        raise HTTPException(
            status_code=503,
            detail="RAG engine has not finished initializing.",
        )


# ---------------------------------------------------------------------
# POST /ingest
# ---------------------------------------------------------------------

@app.post("/ingest")
def ingest(
    file: Annotated[UploadFile, File(...)],
    parser: Annotated[
        Literal["pymupdf4llm", "docling"],
        Form(),
    ] = "pymupdf4llm",
):
    """Parse, chunk, and index an uploaded PDF."""

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="A filename is required.",
        )

    # Strip directory components to prevent path traversal.
    filename = Path(file.filename).name

    if Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported.",
        )

    temp_path = None

    try:
        # Save the uploaded PDF temporarily.
        with tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=".pdf",
            prefix="rag_upload_",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)

            while content := file.file.read(1024 * 1024):
                temp_file.write(content)

        # Select the requested parser.
        if parser == "pymupdf4llm":
            document_parser = PyMuPDFParser()
        else:
            from rag_engine.ingestion.docling_parser import DoclingParser

            document_parser = DoclingParser()

        # Parse the PDF.
        parsed_document = document_parser.parse(temp_path)

        # Preserve the original uploaded filename in chunk metadata.
        parsed_document = parsed_document.model_copy(
            update={"filename": filename}
        )

        # Convert parsed pages into retrieval-ready chunks.
        chunks = app.state.chunker.chunk(parsed_document)

        # Upsert into both retrieval indexes.
        app.state.dense_store.add_chunks(chunks)
        app.state.sparse_index.add_chunks(chunks)

        return {
            "filename": filename,
            "parser": parsed_document.parser_name,
            "total_pages": parsed_document.total_pages,
            "chunks_indexed": len(chunks),
            "parse_time_ms": round(
                parsed_document.parse_time_ms,
                2,
            ),
        }

    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Document ingestion failed: {exc}",
        ) from exc

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

        file.file.close()


# ---------------------------------------------------------------------
# POST /query
# ---------------------------------------------------------------------

@app.post(
    "/query",
    response_model=QueryResponse,
)
def query(request: QueryRequest):
    """Retrieve relevant chunks and generate a grounded answer."""

    try:
        # Step 1: Retrieve candidates.
        candidates = app.state.retriever.search(
            query=request.query,
            mode=request.mode,
        )

        # Step 2: Rerank candidates or bypass reranking.
        if request.use_reranker:
            ranked_candidates, is_confident = (
                app.state.reranker.rerank(
                    query=request.query,
                    candidates=candidates,
                )
            )
        else:
            ranked_candidates = candidates
            is_confident = bool(ranked_candidates)

        # Step 3: Generate a grounded answer.
        response = app.state.generator.generate(
            query=request.query,
            candidates=ranked_candidates,
            is_confident=is_confident,
        )

        return response

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Query processing failed: {exc}",
        ) from exc