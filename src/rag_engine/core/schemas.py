from pydantic import BaseModel, ConfigDict, Field, field_validator


class ParsedPage(BaseModel):
    """Represents one page extracted from a technical document."""

    model_config = ConfigDict(frozen=True)

    page_number: int = Field(ge=1, description="The page number of the document.")
    markdown: str = Field(description="The markdown content of the page.")
    char_count: int = Field(ge=0, description="The number of characters in the markdown content.")

    @field_validator("char_count")
    @classmethod
    def validate_char_count(cls, value: int, info) -> int:
        return value

class ParsedDocument(BaseModel):
    """Standardized output contract for all document parsers."""

    model_config = ConfigDict(frozen=True)

    source_path: str = Field(description="The path to the source document.")
    filename: str = Field(description="The filename of the source document.")
    parser_name: str = Field(description="The name of the parser used to parse the document.")
    total_pages: int = Field(ge=1, description="The total number of pages in the document.")
    parse_time_ms: float = Field(ge=0, description="The time taken to parse the document in milliseconds.")
    pages: list[ParsedPage] = Field(description="A list of parsed pages from the document.")

    @field_validator("pages")
    @classmethod
    def validate_pages(cls, pages: list[ParsedPage])-> list[ParsedPage]:
        page_numbers = [page.page_number for page in pages]

        if len(page_numbers) != len(set(page_numbers)):
            raise ValueError("Duplicate page numbers found in the parsed pages.")

        return pages

class DocumentChunk(BaseModel):
    """Represents a searchable chunk of a technical document."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str = Field(description="A unique identifier for the document chunk.")
    filename: str = Field(description="The filename of the source document.")
    page_number: int = Field(ge=1, description="The page number from which the chunk was extracted.")
    section_header: str | None = Field(default=None, description="The section header associated with the chunk, if any.")
    content: str = Field(description="The content of the document chunk.")
    contains_table: bool = False

class RetrievedChunk(BaseModel):
    """Retrieved document chunk with ranking provenance and relevance scores."""

    chunk: DocumentChunk
    dense_rank: int | None = None
    sparse_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None  # Sigmoid-normalized [0.0, 1.0]

class Citation(BaseModel):
    filename: str
    page_number: int = Field(ge=1)
    section_header: str | None = None


class LLMAnswerSchema(BaseModel):
    """Structured output expected from the LLM."""

    answer: str
    citations: list[Citation]
    refused: bool = False


class QueryResponse(BaseModel):
    """Final response returned by the generation pipeline."""

    answer: str
    citations: list[Citation]
    refused: bool = False
    top_rerank_score: float | None = None
    latency_ms: float = Field(ge=0)