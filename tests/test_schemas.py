import pytest
from pydantic import ValidationError

from rag_engine.core.schemas import (
    DocumentChunk,
    ParsedDocument,
    ParsedPage,
)


def test_parsed_page_valid():
    page = ParsedPage(
        page_number=1,
        markdown="# ESP32-S3 Datasheet",
        char_count=21,
    )

    assert page.page_number == 1
    assert page.char_count == 21


def test_parsed_page_rejects_zero_page():
    with pytest.raises(ValidationError):
        ParsedPage(
            page_number=0,
            markdown="Test",
            char_count=4,
        )


def test_parsed_document_valid():
    document = ParsedDocument(
        source_path="/documents/esp32-s3.pdf",
        filename="esp32-s3.pdf",
        parser_name="pymupdf4llm",
        total_pages=2,
        parse_time_ms=125.5,
        pages=[
            ParsedPage(
                page_number=1,
                markdown="# Introduction",
                char_count=13,
            ),
            ParsedPage(
                page_number=2,
                markdown="# Specifications",
                char_count=16,
            ),
        ],
    )

    assert document.total_pages == 2
    assert len(document.pages) == 2


def test_parsed_document_rejects_duplicate_pages():
    page = ParsedPage(
        page_number=1,
        markdown="Test",
        char_count=4,
    )

    with pytest.raises(ValidationError):
        ParsedDocument(
            source_path="/documents/test.pdf",
            filename="test.pdf",
            parser_name="pymupdf4llm",
            total_pages=2,
            parse_time_ms=100,
            pages=[page, page],
        )


def test_document_chunk_valid():
    chunk = DocumentChunk(
        chunk_id="abc123",
        filename="esp32-s3.pdf",
        page_number=14,
        section_header="Electrical Characteristics",
        content="Operating voltage: 3.3V",
        contains_table=True,
    )

    assert chunk.contains_table is True
    assert chunk.page_number == 14
