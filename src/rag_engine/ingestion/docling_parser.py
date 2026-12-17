import time
from pathlib import Path

from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import (
    DocumentConverter,
    PdfFormatOption,
)

from rag_engine.core.schemas import ParsedDocument, ParsedPage
from rag_engine.ingestion.base import DocumentParser


class DoclingParser(DocumentParser):
    """Extract page-aware Markdown using Docling."""

    # def __init__(self):
    #     pipeline_options = PdfPipelineOptions(
    #         do_ocr=False,
    #     )

    #     self._converter = DocumentConverter(
    #         format_options={
    #             InputFormat.PDF: PdfFormatOption(
    #                 pipeline_options=pipeline_options
    #             )
    #         }
    #     )

    def __init__(self):
        pipeline_options = PdfPipelineOptions(
        do_ocr=False,
    )

        self._converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options,
                backend=PyPdfiumDocumentBackend,
            )
        }
    )

    @property
    def name(self) -> str:
        return "docling"

    def parse(
        self,
        file_path: Path,
        page_range: tuple[int, int] | None = None,
    ) -> ParsedDocument:

        file_path = Path(file_path)

        # Validate input.
        if not file_path.exists():
            raise FileNotFoundError(
                f"PDF file does not exist: {file_path}"
            )

        if not file_path.is_file():
            raise ValueError(
                f"Expected a PDF file: {file_path}"
            )

        if file_path.suffix.lower() != ".pdf":
            raise ValueError(
                f"Expected a .pdf file, got: {file_path.suffix}"
            )

        if page_range is not None:
            start, end = page_range

            if start < 1 or end < start:
                raise ValueError(
                    "page_range must be a 1-indexed inclusive "
                    "tuple with start >= 1 and end >= start"
                )

        # Convert and measure execution time.
        start_time = time.perf_counter()

        result = self._converter.convert(
            file_path,
            page_range=page_range,
        )

        parse_time_ms = (
            time.perf_counter() - start_time
        ) * 1000

        document = result.document

        # Docling page identifiers are not necessarily sequential.
        # Use the page collection's physical page numbers.
        page_numbers = sorted(
            int(page_no)
            for page_no in document.pages
        )

        if page_range is not None:
            requested_start, requested_end = page_range

            page_numbers = [
                page_no
                for page_no in page_numbers
                if requested_start <= page_no <= requested_end
            ]

        pages = []

        for page_no in page_numbers:
            markdown = document.export_to_markdown(
                page_no=page_no
            )

            markdown = markdown.rstrip()

            pages.append(
                ParsedPage(
                    page_number=page_no,
                    markdown=markdown,
                    char_count=len(markdown),
                )
            )

        return ParsedDocument(
            source_path=str(file_path.resolve()),
            filename=file_path.name,
            parser_name=self.name,
            total_pages=len(pages),
            parse_time_ms=parse_time_ms,
            pages=pages,
        )