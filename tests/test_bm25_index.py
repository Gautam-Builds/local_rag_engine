import json

import pytest

from rag_engine.core.schemas import DocumentChunk
from rag_engine.retrieval.bm25_index import (
    BM25Index,
    tokenize_technical,
)


@pytest.fixture
def sample_chunks():
    return [
        DocumentChunk(
            chunk_id="chunk_1",
            content="ESP32-S3 microcontroller technical documentation.",
            filename="esp32.pdf",
            page_number=1,
            section_header="Introduction",
            contains_table=False,
        ),
        DocumentChunk(
            chunk_id="chunk_2",
            content="BMI270_REG_CHIP_ID register is located at address 0x68.",
            filename="bmi270.pdf",
            page_number=2,
            section_header="Register Map",
            contains_table=True,
        ),
        DocumentChunk(
            chunk_id="chunk_3",
            content="The I2C communication protocol supports multiple devices.",
            filename="i2c.pdf",
            page_number=3,
            section_header="Communication",
            contains_table=False,
        ),
    ]


@pytest.fixture
def bm25_index(tmp_path):
    return BM25Index(
        index_path=str(tmp_path / "bm25_chunks.json")
    )


# ---------------------------------------------------------
# Tokenizer tests
# ---------------------------------------------------------


def test_tokenize_technical_identifiers():
    """Technical identifiers should remain intact."""

    text = "ESP32-S3 BMI270_REG_CHIP_ID 0x68"

    tokens = tokenize_technical(text)

    assert tokens == [
        "esp32-s3",
        "bmi270_reg_chip_id",
        "0x68",
    ]


def test_tokenize_is_case_insensitive():
    """Tokenizer should lowercase all tokens."""

    tokens = tokenize_technical(
        "ESP32-S3 Bmi270_Reg_Chip_Id"
    )

    assert tokens == [
        "esp32-s3",
        "bmi270_reg_chip_id",
    ]


def test_tokenize_preserves_dots_and_underscores():
    """Dots, underscores, and hyphens should be preserved."""

    tokens = tokenize_technical(
        "sensor.config BMI270_REG_CHIP_ID ESP32-S3"
    )

    assert tokens == [
        "sensor.config",
        "bmi270_reg_chip_id",
        "esp32-s3",
    ]


def test_tokenize_empty_string():
    assert tokenize_technical("") == []


def test_tokenize_special_characters():
    """Unsupported punctuation should not become tokens."""

    tokens = tokenize_technical(
        "ESP32-S3, BMI270_REG_CHIP_ID! (0x68)"
    )

    assert tokens == [
        "esp32-s3",
        "bmi270_reg_chip_id",
        "0x68",
    ]


# ---------------------------------------------------------
# Initialization tests
# ---------------------------------------------------------


def test_initialization_with_empty_index(bm25_index):
    """Index should initialize correctly without persisted data."""

    assert bm25_index.chunks == []
    assert bm25_index.bm25 is None


def test_initialization_creates_no_file(bm25_index, tmp_path):
    """Empty initialization should not create an index file."""

    assert not (
        tmp_path / "bm25_chunks.json"
    ).exists()


# ---------------------------------------------------------
# Indexing tests
# ---------------------------------------------------------


def test_add_chunks(bm25_index, sample_chunks):
    """Chunks should be indexed and persisted."""

    bm25_index.add_chunks(sample_chunks)

    assert len(bm25_index.chunks) == 3
    assert bm25_index.bm25 is not None

    assert [
        chunk.chunk_id for chunk in bm25_index.chunks
    ] == [
        "chunk_1",
        "chunk_2",
        "chunk_3",
    ]


def test_add_empty_chunks(bm25_index):
    """Adding empty input should not fail."""

    bm25_index.add_chunks([])

    assert bm25_index.chunks == []
    assert bm25_index.bm25 is None


def test_add_chunks_persists_json(
    bm25_index,
    sample_chunks,
    tmp_path,
):
    """Index should be persisted as readable JSON."""

    bm25_index.add_chunks(sample_chunks)

    index_path = tmp_path / "bm25_chunks.json"

    assert index_path.exists()

    data = json.loads(
        index_path.read_text(encoding="utf-8")
    )

    assert len(data) == 3
    assert data[0]["chunk_id"] == "chunk_1"
    assert data[0]["content"] == (
        "ESP32-S3 microcontroller technical documentation."
    )


def test_add_chunks_creates_parent_directories(
    sample_chunks,
    tmp_path,
):
    """Persistence should create missing parent directories."""

    index_path = (
        tmp_path / "nested" / "index" / "bm25.json"
    )

    index = BM25Index(index_path=str(index_path))

    index.add_chunks(sample_chunks)

    assert index_path.exists()


def test_add_chunks_does_not_duplicate_ids(
    bm25_index,
    sample_chunks,
):
    """Repeated chunk IDs should update rather than duplicate."""

    bm25_index.add_chunks(sample_chunks)

    updated_chunk = DocumentChunk(
        chunk_id="chunk_1",
        content="Updated ESP32-S3 documentation.",
        filename="updated.pdf",
        page_number=5,
        section_header="Updated",
        contains_table=False,
    )

    bm25_index.add_chunks([updated_chunk])

    assert len(bm25_index.chunks) == 3

    chunk = next(
        c for c in bm25_index.chunks
        if c.chunk_id == "chunk_1"
    )

    assert chunk.content == "Updated ESP32-S3 documentation."
    assert chunk.filename == "updated.pdf"
    assert chunk.page_number == 5


# ---------------------------------------------------------
# Persistence tests
# ---------------------------------------------------------


def test_load_persisted_chunks(
    tmp_path,
    sample_chunks,
):
    """A new instance should restore previously indexed chunks."""

    index_path = tmp_path / "bm25_chunks.json"

    first_index = BM25Index(
        index_path=str(index_path)
    )

    first_index.add_chunks(sample_chunks)

    second_index = BM25Index(
        index_path=str(index_path)
    )

    assert len(second_index.chunks) == 3
    assert second_index.bm25 is not None

    assert second_index.chunks[0].chunk_id == "chunk_1"
    assert second_index.chunks[1].chunk_id == "chunk_2"


def test_loaded_index_can_search(
    tmp_path,
    sample_chunks,
):
    """Restored index should support retrieval."""

    index_path = tmp_path / "bm25_chunks.json"

    first_index = BM25Index(
        index_path=str(index_path)
    )

    first_index.add_chunks(sample_chunks)

    second_index = BM25Index(
        index_path=str(index_path)
    )

    results = second_index.search(
        "BMI270_REG_CHIP_ID",
        top_k=5,
    )

    assert len(results) > 0
    assert results[0].chunk_id == "chunk_2"


# ---------------------------------------------------------
# Search tests
# ---------------------------------------------------------


def test_search_returns_relevant_chunks(
    bm25_index,
    sample_chunks,
):
    """Search should return relevant documents."""

    bm25_index.add_chunks(sample_chunks)

    results = bm25_index.search(
        "BMI270_REG_CHIP_ID",
        top_k=5,
    )

    assert len(results) > 0
    assert results[0].chunk_id == "chunk_2"


def test_search_preserves_technical_identifiers(
    bm25_index,
    sample_chunks,
):
    """Exact engineering identifiers should be searchable."""

    bm25_index.add_chunks(sample_chunks)

    results = bm25_index.search(
        "ESP32-S3",
        top_k=5,
    )

    assert len(results) > 0
    assert results[0].chunk_id == "chunk_1"


def test_search_returns_top_k(
    bm25_index,
    sample_chunks,
):
    """Search should respect the requested result limit."""

    bm25_index.add_chunks(sample_chunks)

    results = bm25_index.search(
        "technical documentation",
        top_k=1,
    )

    assert len(results) <= 1


def test_search_empty_index(bm25_index):
    """Searching an empty index should return no results."""

    results = bm25_index.search(
        "ESP32-S3",
        top_k=10,
    )

    assert results == []


def test_search_no_matching_tokens(
    bm25_index,
    sample_chunks,
):
    """Unknown terms should produce no positive-score hits."""

    bm25_index.add_chunks(sample_chunks)

    results = bm25_index.search(
        "zzzz_unknown_identifier_12345",
        top_k=10,
    )

    assert results == []


def test_search_empty_query(
    bm25_index,
    sample_chunks,
):
    """Empty query should return no results."""

    bm25_index.add_chunks(sample_chunks)

    results = bm25_index.search(
        "",
        top_k=10,
    )

    assert results == []


@pytest.mark.parametrize("top_k", [0, -1, -10])
def test_search_invalid_top_k(
    bm25_index,
    sample_chunks,
    top_k,
):
    """Non-positive top_k should return an empty list."""

    bm25_index.add_chunks(sample_chunks)

    results = bm25_index.search(
        "ESP32-S3",
        top_k=top_k,
    )

    assert results == []


def test_search_default_top_k(
    bm25_index,
    sample_chunks,
):
    """Default top_k should be 20."""

    bm25_index.add_chunks(sample_chunks)

    results = bm25_index.search(
        "ESP32-S3 BMI270_REG_CHIP_ID I2C"
    )

    assert len(results) <= 20


def test_search_returns_document_chunks(
    bm25_index,
    sample_chunks,
):
    """Search results should be DocumentChunk instances."""

    bm25_index.add_chunks(sample_chunks)

    results = bm25_index.search(
        "ESP32-S3",
        top_k=5,
    )

    assert all(
        isinstance(chunk, DocumentChunk)
        for chunk in results
    )