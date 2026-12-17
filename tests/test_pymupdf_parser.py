from pathlib import Path

import pytest

from rag_engine.core.schemas import ParsedDocument
from rag_engine.ingestion.pymupdf_parser import PyMuPDFParser

SAMPLE_PDF = Path("data/samples/bmi270.pdf")


@pytest.fixture
def parser():
    return PyMuPDFParser()


def test_parser_name(parser):
    assert parser.name == "pymupdf4llm"


def test_parse_real_datasheet(parser):
    if not SAMPLE_PDF.exists():
        pytest.skip("BMI270 sample PDF not found.")

    doc = parser.parse(SAMPLE_PDF)

    assert isinstance(doc, ParsedDocument)
    assert doc.parser_name == "pymupdf4llm"
    assert doc.filename == "bmi270.pdf"

    assert doc.total_pages > 0
    assert len(doc.pages) == doc.total_pages
    assert doc.parse_time_ms > 0

    # Verify 1-indexed sequential page numbering.
    assert [page.page_number for page in doc.pages] == list(
        range(1, doc.total_pages + 1)
    )

    for page in doc.pages:
        assert page.char_count == len(page.markdown)


def test_missing_file_raises_error(parser):
    with pytest.raises(FileNotFoundError):
        parser.parse(Path("data/samples/missing.pdf"))


def test_non_pdf_file_raises_error(parser, tmp_path):
    text_file = tmp_path / "document.txt"
    text_file.write_text("This is not a PDF.")

    with pytest.raises(ValueError):
        parser.parse(text_file)


def test_invalid_page_range_raises_error(parser, tmp_path):
    fake_pdf = tmp_path / "document.pdf"
    fake_pdf.write_bytes(b"%PDF-fake")

    with pytest.raises(ValueError):
        parser.parse(fake_pdf, page_range=(0, 5))

    with pytest.raises(ValueError):
        parser.parse(fake_pdf, page_range=(10, 5))


def test_page_range_uses_zero_indexed_pages(
    parser, monkeypatch, tmp_path
):
    fake_pdf = tmp_path / "range.pdf"
    fake_pdf.write_bytes(b"%PDF-fake")

    mock_pages = [
        {
            "metadata": {"page_number": 75},
            "text": "Page 75",
        },
        {
            "metadata": {"page_number": 76},
            "text": "Page 76",
        },
        {
            "metadata": {"page_number": 77},
            "text": "Page 77",
        },
    ]

    captured_kwargs = {}

    def mock_to_markdown(*args, **kwargs):
        captured_kwargs.update(kwargs)
        return mock_pages

    monkeypatch.setattr(
        "rag_engine.ingestion.pymupdf_parser.pymupdf4llm.to_markdown",
        mock_to_markdown,
    )

    doc = parser.parse(fake_pdf, page_range=(75, 77))

    assert captured_kwargs["pages"] == [74, 75, 76]
    assert captured_kwargs["use_ocr"] is False

    assert doc.total_pages == 3
    assert [page.page_number for page in doc.pages] == [
        75, 76, 77
    ]


def test_page_range_preserves_empty_pages(
    parser, monkeypatch, tmp_path
):
    fake_pdf = tmp_path / "empty_range.pdf"
    fake_pdf.write_bytes(b"%PDF-fake")

    mock_pages = [
        {
            "metadata": {"page_number": 75},
            "text": "Page 75 content",
        },
        {
            "metadata": {"page_number": 76},
            "text": "",
        },
        {
            "metadata": {"page_number": 77},
            "text": "Page 77 content",
        },
    ]

    monkeypatch.setattr(
        "rag_engine.ingestion.pymupdf_parser.pymupdf4llm.to_markdown",
        lambda *args, **kwargs: mock_pages,
    )

    doc = parser.parse(fake_pdf, page_range=(75, 77))

    assert doc.total_pages == 3
    assert len(doc.pages) == 3

    assert doc.pages[1].page_number == 76
    assert doc.pages[1].markdown == ""
    assert doc.pages[1].char_count == 0


def test_empty_pages_are_preserved(parser, monkeypatch, tmp_path):
    fake_pdf = tmp_path / "empty_pages.pdf"
    fake_pdf.write_bytes(b"%PDF-fake")

    mock_pages = [
        {
            "metadata": {"page_number": 1},
            "text": "# Introduction\n",
        },
        {
            "metadata": {"page_number": 2},
            "text": "",
        },
    ]

    monkeypatch.setattr(
        "rag_engine.ingestion.pymupdf_parser.pymupdf4llm.to_markdown",
        lambda *args, **kwargs: mock_pages,
    )

    doc = parser.parse(fake_pdf)

    assert doc.total_pages == 2
    assert len(doc.pages) == 2

    assert doc.pages[1].page_number == 2
    assert doc.pages[1].markdown == ""
    assert doc.pages[1].char_count == 0


def test_zero_indexed_legacy_metadata(
    parser, monkeypatch, tmp_path
):
    fake_pdf = tmp_path / "legacy.pdf"
    fake_pdf.write_bytes(b"%PDF-fake")

    mock_pages = [
        {"metadata": {"page": 0}, "text": "Page one"},
        {"metadata": {"page": 1}, "text": "Page two"},
    ]

    monkeypatch.setattr(
        "rag_engine.ingestion.pymupdf_parser.pymupdf4llm.to_markdown",
        lambda *args, **kwargs: mock_pages,
    )

    doc = parser.parse(fake_pdf)

    assert [p.page_number for p in doc.pages] == [1, 2]


def test_page_range_with_legacy_metadata(
    parser, monkeypatch, tmp_path
):
    fake_pdf = tmp_path / "legacy_range.pdf"
    fake_pdf.write_bytes(b"%PDF-fake")

    mock_pages = [
        {"metadata": {"page": 0}, "text": "Page 75"},
        {"metadata": {"page": 1}, "text": "Page 76"},
    ]

    monkeypatch.setattr(
        "rag_engine.ingestion.pymupdf_parser.pymupdf4llm.to_markdown",
        lambda *args, **kwargs: mock_pages,
    )

    doc = parser.parse(fake_pdf, page_range=(75, 76))

    assert [p.page_number for p in doc.pages] == [75, 76]