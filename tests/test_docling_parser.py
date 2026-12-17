from types import SimpleNamespace

import pytest

from rag_engine.ingestion.docling_parser import DoclingParser


@pytest.fixture
def parser():
    return DoclingParser()

def test_page_range_is_forwarded_to_docling(
    parser, monkeypatch, tmp_path
):
    fake_pdf = tmp_path / "range.pdf"
    fake_pdf.write_bytes(b"%PDF-fake")

    captured = {}

    class MockDocument:
        def __init__(self):
            self.pages = {
                75: object(),
                76: object(),
                77: object(),
            }

        def export_to_markdown(self, page_no):
            return f"Page {page_no}"

    def mock_convert(file_path, page_range=None):
        captured["page_range"] = page_range
        return SimpleNamespace(document=MockDocument())

    monkeypatch.setattr(
        parser._converter,
        "convert",
        mock_convert,
    )

    doc = parser.parse(fake_pdf, page_range=(75, 77))

    assert captured["page_range"] == (75, 77)
    assert [p.page_number for p in doc.pages] == [75, 76, 77]


def test_empty_pages_are_preserved_in_page_range(
    parser, monkeypatch, tmp_path
):
    fake_pdf = tmp_path / "empty_range.pdf"
    fake_pdf.write_bytes(b"%PDF-fake")

    class MockDocument:
        def __init__(self):
            self.pages = {
                75: object(),
                76: object(),
                77: object(),
            }

        def export_to_markdown(self, page_no):
            if page_no == 76:
                return ""
            return f"Page {page_no}"

    monkeypatch.setattr(
        parser._converter,
        "convert",
        lambda *args, **kwargs: SimpleNamespace(
            document=MockDocument()
        ),
    )

    doc = parser.parse(fake_pdf, page_range=(75, 77))

    assert len(doc.pages) == 3
    assert doc.pages[1].page_number == 76
    assert doc.pages[1].markdown == ""
    assert doc.pages[1].char_count == 0