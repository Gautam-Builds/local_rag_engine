import hashlib
from dataclasses import dataclass

from rag_engine.core.config import get_settings
from rag_engine.core.schemas import DocumentChunk, ParsedDocument, ParsedPage


@dataclass
class _Block:
    kind: str
    content: str


class MarkdownChunker:
    """Structure-aware Markdown chunker for technical documents."""

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        max_table_chars: int | None = None,
    ):
        settings = get_settings()
        resolved_chunk_size = (
            settings.chunk_size if chunk_size is None else chunk_size
        )
        resolved_chunk_overlap = (
            settings.chunk_overlap if chunk_overlap is None else chunk_overlap
        )
        resolved_max_table_chars = (
            settings.max_table_chars
            if max_table_chars is None
            else max_table_chars
        )

        if resolved_chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

        if resolved_chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative")

        if resolved_chunk_overlap >= resolved_chunk_size:
            raise ValueError(
                "chunk_overlap must be smaller than chunk_size"
            )

        if resolved_max_table_chars <= 0:
            raise ValueError("max_table_chars must be positive")

        self.chunk_size = resolved_chunk_size
        self.chunk_overlap = resolved_chunk_overlap
        self.max_table_chars = resolved_max_table_chars

    def _segment_blocks(self, markdown: str) -> list[_Block]:
        """Split Markdown into heading, table, and prose blocks."""

        lines = markdown.splitlines()

        blocks = []
        prose_buffer = []

        def flush_prose():
            if prose_buffer:
                text = "\n".join(prose_buffer).strip()

                if text:
                    blocks.append(
                        _Block("prose", text)
                    )

                prose_buffer.clear()

        idx = 0

        while idx < len(lines):
            line = lines[idx]
            stripped = line.strip()

            if not stripped:
                flush_prose()
                idx += 1
                continue

            # Heading block: H1, H2, or H3.
            if stripped.startswith(("# ", "## ", "### ")):
                flush_prose()

                blocks.append(
                    _Block("heading", stripped)
                )

                idx += 1
                continue

            # Consecutive Markdown table rows.
            if stripped.startswith("|"):
                flush_prose()

                table_lines = []

                while (
                    idx < len(lines)
                    and lines[idx].strip().startswith("|")
                ):
                    table_lines.append(lines[idx].rstrip())
                    idx += 1

                blocks.append(
                    _Block(
                        "table",
                        "\n".join(table_lines),
                    )
                )

                continue

            prose_buffer.append(line.rstrip())
            idx += 1

        flush_prose()

        return blocks

    def _split_large_table(self, table: str) -> list[str]:
        """Split oversized tables while repeating their header."""

        if len(table) <= self.max_table_chars:
            return [table]

        rows = table.splitlines()

        if len(rows) <= 2:
            # A table with only a header and separator cannot
            # be meaningfully divided by rows.
            return [table]

        header = rows[:2]
        data_rows = rows[2:]

        header_text = "\n".join(header)
        header_size = len(header_text) + 1

        chunks = []
        current_rows = []
        current_size = header_size

        for row in data_rows:
            row_size = len(row) + 1

            if (
                current_rows
                and current_size + row_size > self.max_table_chars
            ):
                chunks.append(
                    "\n".join(header + current_rows)
                )

                current_rows = []
                current_size = header_size

            current_rows.append(row)
            current_size += row_size

        if current_rows:
            chunks.append(
                "\n".join(header + current_rows)
            )

        return chunks

    def _make_chunk(
        self,
        doc: ParsedDocument,
        page_number: int,
        chunk_idx: int,
        content: str,
        section_header: str | None,
        contains_table: bool,
    ) -> DocumentChunk:

        raw = (
            f"{doc.filename}:"
            f"{page_number}:"
            f"{chunk_idx}:"
            f"{doc.parser_name}"
        )

        chunk_id = hashlib.sha256(
            raw.encode()
        ).hexdigest()[:16]

        return DocumentChunk(
            chunk_id=chunk_id,
            filename=doc.filename,
            page_number=page_number,
            section_header=section_header,
            content=content.strip(),
            contains_table=contains_table,
        )

    def _chunk_page(
        self,
        doc: ParsedDocument,
        page: ParsedPage,
    ) -> list[DocumentChunk]:
        """Chunk a single parsed page into retrieval-ready chunks."""
        # A heading from the previous page must not become the context
        # for a table on this page unless the heading appears again here.
        current_section_header = None

        blocks = self._segment_blocks(page.markdown)

        page_chunks = []
        current_content = []
        current_contains_table = False

        def current_text():
            return "\n\n".join(current_content).strip()

        def flush_chunk():
            nonlocal current_content
            nonlocal current_contains_table

            content = current_text()

            if not content:
                return

            page_chunks.append(
                self._make_chunk(
                    doc=doc,
                    page_number=page.page_number,
                    chunk_idx=len(page_chunks),
                    content=content,
                    section_header=current_section_header,
                    contains_table=current_contains_table,
                )
            )

            current_content = []
            current_contains_table = False

        def add_prose(text: str):
            nonlocal current_content

            # Split unusually long prose blocks at paragraph/
            # character boundaries rather than losing content.
            remaining = text

            while remaining:
                existing = current_text()

                separator_size = 2 if existing else 0

                available = (
                    self.chunk_size
                    - len(existing)
                    - separator_size
                )

                if available <= 0:
                    old_content = existing
                    flush_chunk()

                    if self.chunk_overlap:
                        overlap = old_content[
                            -self.chunk_overlap:
                        ]

                        current_content = [overlap]

                    continue

                if len(remaining) <= available:
                    current_content.append(remaining)
                    remaining = ""
                    continue

                # Prefer a whitespace boundary.
                split_at = remaining.rfind(
                    " ",
                    0,
                    available + 1,
                )

                if split_at <= 0:
                    split_at = available

                piece = remaining[:split_at].strip()

                if piece:
                    current_content.append(piece)

                remaining = remaining[split_at:].strip()

                old_content = current_text()
                flush_chunk()

                if self.chunk_overlap and old_content:
                    overlap = old_content[
                        -self.chunk_overlap:
                    ]

                    current_content = [overlap]

        for block in blocks:

            if block.kind == "heading":
                flush_chunk()

                current_section_header = block.content
                continue

            if block.kind == "prose":
                add_prose(block.content)
                continue

            if block.kind == "table":
                # Tables are isolated from prose chunks.
                flush_chunk()

                table_parts = self._split_large_table(
                    block.content
                )

                for table_part in table_parts:
                    content = table_part

                    if current_section_header:
                        content = (
                            f"{current_section_header}\n\n"
                            f"{table_part}"
                        )

                    page_chunks.append(
                        self._make_chunk(
                            doc=doc,
                            page_number=page.page_number,
                            chunk_idx=len(page_chunks),
                            content=content,
                            section_header=current_section_header,
                            contains_table=True,
                        )
                    )

        flush_chunk()
        return page_chunks

    def chunk(
        self,
        doc: ParsedDocument,
    ) -> list[DocumentChunk]:
        """Convert a ParsedDocument into retrieval-ready chunks."""

        all_chunks = []

        for page in doc.pages:
            all_chunks.extend(self._chunk_page(doc, page))

        return all_chunks