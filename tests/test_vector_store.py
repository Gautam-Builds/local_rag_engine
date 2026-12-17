from unittest.mock import MagicMock, patch

import pytest

from rag_engine.core.schemas import DocumentChunk
from rag_engine.retrieval.vector_store import DenseVectorStore


@pytest.fixture
def mock_chroma():
    """Mock ChromaDB client and collection."""

    with patch("rag_engine.retrieval.vector_store.chromadb.PersistentClient") as client:
        mock_collection = MagicMock()

        client.return_value.get_or_create_collection.return_value = (
            mock_collection
        )

        yield client, mock_collection


@pytest.fixture
def vector_store(mock_chroma):
    """Create a DenseVectorStore with mocked ChromaDB."""

    return DenseVectorStore(
        path="./test_chroma_db",
        collection_name="test_chunks",
    )


@pytest.fixture
def sample_chunks():
    """Provide sample document chunks."""

    return [
        DocumentChunk(
            chunk_id="chunk_1",
            content="Introduction to machine learning.",
            filename="ml.pdf",
            page_number=1,
            section_header="Introduction",
            contains_table=False,
        ),
        DocumentChunk(
            chunk_id="chunk_2",
            content="Deep learning uses neural networks.",
            filename="ml.pdf",
            page_number=2,
            section_header="Deep Learning",
            contains_table=True,
        ),
    ]


def test_initialization(mock_chroma):
    """Test persistent ChromaDB initialization."""

    mock_client, _ = mock_chroma

    store = DenseVectorStore(
        path="./test_db",
        collection_name="test_collection",
    )

    mock_client.assert_called_once_with(path="./test_db")

    mock_client.return_value.get_or_create_collection.assert_called_once()

    assert store.collection is not None


def test_add_chunks(vector_store, mock_chroma, sample_chunks):
    """Test inserting document chunks using upsert."""

    _, mock_collection = mock_chroma

    vector_store.add_chunks(sample_chunks)

    mock_collection.upsert.assert_called_once_with(
        ids=["chunk_1", "chunk_2"],
        documents=[
            "Introduction to machine learning.",
            "Deep learning uses neural networks.",
        ],
        metadatas=[
            {
                "filename": "ml.pdf",
                "page_number": 1,
                "section_header": "Introduction",
                "contains_table": False,
            },
            {
                "filename": "ml.pdf",
                "page_number": 2,
                "section_header": "Deep Learning",
                "contains_table": True,
            },
        ],
    )



def test_add_empty_chunks(vector_store, mock_chroma):
    """Test that empty input does not trigger an upsert."""

    _, mock_collection = mock_chroma

    vector_store.add_chunks([])

    mock_collection.upsert.assert_not_called()


def test_search_returns_ranked_chunks(
    vector_store,
    mock_chroma,
    sample_chunks,
):
    """Test retrieving chunks in ChromaDB ranking order."""

    _, mock_collection = mock_chroma

    mock_collection.query.return_value = {
        "ids": [["chunk_2", "chunk_1"]],
        "documents": [[
            "Deep learning uses neural networks.",
            "Introduction to machine learning.",
        ]],
        "metadatas": [[
            {
                "filename": "ml.pdf",
                "page_number": 2,
                "section_header": "Deep Learning",
                "contains_table": True,
            },
            {
                "filename": "ml.pdf",
                "page_number": 1,
                "section_header": "Introduction",
                "contains_table": False,
            },
        ]],
    }

    results = vector_store.search(
        query="Explain deep learning",
        top_k=2,
    )

    mock_collection.query.assert_called_once_with(
        query_texts=["Explain deep learning"],
        n_results=2,
        include=["documents", "metadatas"],
    )

    assert len(results) == 2

    assert results[0].chunk_id == "chunk_2"
    assert results[1].chunk_id == "chunk_1"

    assert results[0].content == "Deep learning uses neural networks."
    assert results[0].page_number == 2
    assert results[0].contains_table is True

    assert results[1].page_number == 1
    assert results[1].contains_table is False


def test_search_returns_empty_results(
    vector_store,
    mock_chroma,
):
    """Test search when ChromaDB returns no matches."""

    _, mock_collection = mock_chroma

    mock_collection.query.return_value = {
        "ids": [[]],
        "documents": [[]],
        "metadatas": [[]],
    }

    results = vector_store.search(
        query="nonexistent content",
        top_k=10,
    )

    assert results == []


@pytest.mark.parametrize("top_k", [0, -1, -10])
def test_search_invalid_top_k(
    vector_store,
    mock_chroma,
    top_k,
):
    """Test that non-positive top_k returns an empty list."""

    _, mock_collection = mock_chroma

    results = vector_store.search(
        query="machine learning",
        top_k=top_k,
    )

    assert results == []
    mock_collection.query.assert_not_called()


def test_search_uses_default_top_k(
    vector_store,
    mock_chroma,
):
    """Test the default top_k value."""

    _, mock_collection = mock_chroma

    mock_collection.query.return_value = {
        "ids": [[]],
        "documents": [[]],
        "metadatas": [[]],
    }

    vector_store.search("machine learning")

    mock_collection.query.assert_called_once_with(
        query_texts=["machine learning"],
        n_results=20,
        include=["documents", "metadatas"],
    )

def test_add_chunks_handles_empty_metadata(
    vector_store,
    mock_chroma,
):
    """Test metadata handling with valid default values."""

    _, mock_collection = mock_chroma

    chunk = DocumentChunk(
        chunk_id="chunk_3",
        content="Sample content",
        filename="",
        page_number=1,
        section_header="",
        contains_table=False,
    )

    vector_store.add_chunks([chunk])

    mock_collection.upsert.assert_called_once_with(
        ids=["chunk_3"],
        documents=["Sample content"],
        metadatas=[
            {
                "filename": "",
                "page_number": 1,
                "section_header": "",
                "contains_table": False,
            }
        ],
    )