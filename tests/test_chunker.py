from rag_engine.core.schemas import ParsedDocument, ParsedPage
from rag_engine.ingestion.chunker import MarkdownChunker


def make_document(pages: list[ParsedPage]) -> ParsedDocument:
    return ParsedDocument(
        source_path="bmi270.pdf",
        filename="bmi270.pdf",
        parser_name="test",
        total_pages=len(pages),
        parse_time_ms=1.0,
        pages=pages,
    )


def test_table_chunk_contains_register_context():
    page = ParsedPage(
        page_number=75,
        markdown="""
## 5.2.3 Register (0x03) STATUS

| Address | Bit | Name | Description | Reset | Access |
|---------|-----|------|-------------|-------|--------|
| 0x03 | | STATUS | | 0x10 | |
| 0x03 | 4 | cmd_rdy | CMD decoder status | 0x1 | R |
""",
        char_count=200,
    )

    chunks = MarkdownChunker().chunk(make_document([page]))

    table_chunks = [
        chunk for chunk in chunks
        if chunk.contains_table
    ]

    assert len(table_chunks) == 1

    chunk = table_chunks[0]

    assert chunk.section_header == "## 5.2.3 Register (0x03) STATUS"
    assert "0x03" in chunk.content
    assert "STATUS" in chunk.content
    assert "cmd_rdy" in chunk.content


def test_register_context_does_not_leak_between_pages():
    pages = [
        ParsedPage(
            page_number=75,
            markdown="""
## 5.2.3 Register (0x03) STATUS

| Address | Bit | Name |
|---------|-----|------|
| 0x03 | 4 | cmd_rdy |
""",
            char_count=100,
        ),
        ParsedPage(
            page_number=76,
            markdown="""
| Address | Bit | Name |
|---------|-----|------|
| 0x04 | 7...0 | aux_x_7_0 |
""",
            char_count=100,
        ),
    ]

    chunks = MarkdownChunker().chunk(make_document(pages))

    second_page_tables = [
        chunk for chunk in chunks
        if chunk.page_number == 76 and chunk.contains_table
    ]

    assert len(second_page_tables) == 1
    assert second_page_tables[0].section_header is None
    assert "STATUS" not in second_page_tables[0].content