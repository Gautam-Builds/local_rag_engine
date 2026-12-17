from pathlib import Path
from time import perf_counter

import pymupdf4llm

from rag_engine.core.schemas import ParsedDocument, ParsedPage

from .base import DocumentParser


class PyMuPDFParser(DocumentParser):
    """Extract page-aware Markdown using PyMuPDF4LLM."""

    @property
    def name(self) -> str:
        return "pymupdf4llm"

    def parse(
        self,
        file_path: Path,
        page_range: tuple[int, int] | None = None,
    ) -> ParsedDocument:

        file_path = Path(file_path)

        # 1. Validate input.
        if not file_path.exists():
            raise FileNotFoundError(
                f"PDF file not found: {file_path}"
            )

        if not file_path.is_file():
            raise ValueError(
                f"Expected a file, but got a directory: {file_path}"
            )

        if file_path.suffix.lower() != ".pdf":
            raise ValueError(
                f"Expected a PDF file, but got: {file_path.suffix}"
            )

        if page_range is not None:
            start, end = page_range

            if start < 1 or end < start:
                raise ValueError(
                    "page_range must be a 1-indexed inclusive "
                    "tuple with start >= 1 and end >= start"
                )

        # 2. Convert 1-indexed range to zero-indexed page indices.
        pages_to_parse = None
        expected_page_numbers = None

        if page_range is not None:
            start, end = page_range

            pages_to_parse = list(range(start - 1, end))
            expected_page_numbers = list(range(start, end + 1))

        # 3. Extract page-aware Markdown.
        start_time = perf_counter()

        raw_pages = pymupdf4llm.to_markdown(
            str(file_path),
            page_chunks=True,
            pages=pages_to_parse,
            use_ocr=False,
        )

        parse_time_ms = (
            perf_counter() - start_time
        ) * 1000

        # 4. Determine legacy page metadata convention.
        legacy_values = []

        for chunk in raw_pages:
            metadata = chunk.get("metadata") or {}

            if metadata.get("page_number") is None:
                value = metadata.get("page")

                if value is not None:
                    legacy_values.append(int(value))

        legacy_offset = 1 if 0 in legacy_values else 0

        # 5. Convert extracted pages into our standard contract.
        pages: list[ParsedPage] = []

        for idx, chunk in enumerate(raw_pages):
            metadata = chunk.get("metadata") or {}

            if metadata.get("page_number") is not None:
                page_number = int(metadata["page_number"])

            elif expected_page_numbers is not None:
                # For a selected subset, preserve original PDF
                # page numbers even with legacy metadata.
                page_number = expected_page_numbers[idx]

            elif metadata.get("page") is not None:
                page_number = (
                    int(metadata["page"]) + legacy_offset
                )

            else:
                page_number = idx + 1

            markdown = (chunk.get("text") or "").rstrip()

            pages.append(
                ParsedPage(
                    page_number=page_number,
                    markdown=markdown,
                    char_count=len(markdown),
                )
            )

        # 6. Build standardized document.
        return ParsedDocument(
            source_path=str(file_path.resolve()),
            filename=file_path.name,
            parser_name=self.name,
            total_pages=len(pages),
            parse_time_ms=parse_time_ms,
            pages=pages,
        )