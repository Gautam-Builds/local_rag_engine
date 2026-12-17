from abc import ABC, abstractmethod
from pathlib import Path

from rag_engine.core.schemas import ParsedDocument


class DocumentParser(ABC):
    """Interface for converting technical PDFs into page-aware Markdown."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Identifier used in logs and benchmark reports."""
        ...

    @abstractmethod
    def parse(self, file_path: Path) -> ParsedDocument:
        """Parse a PDF into a structured, page-indexed document."""
        ...