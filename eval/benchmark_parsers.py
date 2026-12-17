import argparse
import statistics
from pathlib import Path

from rag_engine.core.schemas import ParsedDocument
from rag_engine.ingestion.chunker import MarkdownChunker
from rag_engine.ingestion.docling_parser import DoclingParser
from rag_engine.ingestion.pymupdf_parser import PyMuPDFParser


def find_table_heavy_page(doc: ParsedDocument):
    """Find the page with the most Markdown table rows."""
    if not doc.pages:
        return None

    return max(
        doc.pages,
        key=lambda page: sum(
            line.strip().startswith("|")
            for line in page.markdown.splitlines()
        ),
    )


def validate_page_range(
    doc: ParsedDocument,
    start: int,
    end: int,
):
    """Ensure a parser returned exactly the requested pages."""
    expected = list(range(start, end + 1))
    actual = [page.page_number for page in doc.pages]

    if actual != expected:
        raise ValueError(
            f"{doc.parser_name} returned pages {actual}, "
            f"expected {expected}"
        )


def collect_metrics(
    doc: ParsedDocument,
    chunker: MarkdownChunker,
):
    """Collect extraction and chunking metrics for one run."""
    chunks = chunker.chunk(doc)

    return {
        "parse_time_ms": doc.parse_time_ms,
        "pages_per_sec": (
            len(doc.pages) / (doc.parse_time_ms / 1000)
            if doc.parse_time_ms > 0
            else 0
        ),
        "total_chars": sum(
            page.char_count for page in doc.pages
        ),
        "total_chunks": len(chunks),
        "table_chunks": sum(
            chunk.contains_table for chunk in chunks
        ),
        "doc": doc,
    }


def summarize_runs(run_metrics):
    """Calculate timing statistics across measured runs."""
    times = [
        result["parse_time_ms"]
        for result in run_metrics
    ]

    throughputs = [
        result["pages_per_sec"]
        for result in run_metrics
    ]

    # Extraction counts should be deterministic. Use the final
    # measured run for the displayed counts and sample Markdown.
    final = run_metrics[-1]

    return {
        "median_time_ms": statistics.median(times),
        "min_time_ms": min(times),
        "max_time_ms": max(times),
        "median_pages_per_sec": statistics.median(throughputs),
        "total_chars": final["total_chars"],
        "total_chunks": final["total_chunks"],
        "table_chunks": final["table_chunks"],
        "doc": final["doc"],
    }


def print_parser_summary(name: str, summary: dict, runs: int):
    print(f"\n{'=' * 65}")
    print(f"Parser: {name}")
    print("=" * 65)

    print(f"Measured runs:  {runs}")
    print(f"Pages:          {summary['doc'].total_pages}")
    print(f"Median time:    {summary['median_time_ms']:.2f} ms")
    print(f"Min time:       {summary['min_time_ms']:.2f} ms")
    print(f"Max time:       {summary['max_time_ms']:.2f} ms")
    print(
        f"Median pages/s: "
        f"{summary['median_pages_per_sec']:.2f}"
    )
    print(f"Total chars:    {summary['total_chars']:,}")
    print(f"Total chunks:   {summary['total_chunks']}")
    print(f"Table chunks:   {summary['table_chunks']}")


def save_sample(
    name: str,
    doc: ParsedDocument,
    output_dir: Path,
):
    sample_page = find_table_heavy_page(doc)

    if sample_page is None:
        return

    output_path = output_dir / f"{name}_sample.md"

    output_path.write_text(
        sample_page.markdown,
        encoding="utf-8",
    )

    print(f"Sample page:    {sample_page.page_number}")
    print(f"Markdown saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark PyMuPDF4LLM against Docling "
            "using repeated, same-page-range runs."
        )
    )

    parser.add_argument(
        "--pdf",
        type=Path,
        default=Path("data/samples/bmi270.pdf"),
    )

    parser.add_argument(
        "--start-page",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--end-page",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Number of measured runs per parser (default: 3).",
    )

    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=1,
        help="Number of unmeasured warm-up runs per parser (default: 1).",
    )

    args = parser.parse_args()

    if not args.pdf.exists():
        raise FileNotFoundError(args.pdf)

    if not args.pdf.is_file():
        raise ValueError(f"Expected a PDF file: {args.pdf}")

    if args.start_page < 1 or args.end_page < args.start_page:
        raise ValueError("Invalid page range")

    if args.runs < 1:
        raise ValueError("--runs must be at least 1")

    if args.warmup_runs < 0:
        raise ValueError("--warmup-runs cannot be negative")

    page_range = (args.start_page, args.end_page)

    output_dir = Path("eval/outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    chunker = MarkdownChunker(
        chunk_size=800,
        chunk_overlap=120,
        max_table_chars=2500,
    )

    # Reuse parser instances so model initialization is not
    # repeatedly included in the measured runs.
    parsers = {
        "pymupdf": PyMuPDFParser(),
        "docling": DoclingParser(),
    }

    print(f"PDF: {args.pdf}")
    print(f"Benchmark pages: {args.start_page}-{args.end_page}")
    print(f"Warm-up runs per parser: {args.warmup_runs}")
    print(f"Measured runs per parser: {args.runs}")
    print("OCR: disabled in both parser configurations")

    # Warm-up: excluded from timing statistics.
    if args.warmup_runs:
        print("\nRunning warm-up...")

        for warmup in range(args.warmup_runs):
            print(
                f"Warm-up {warmup + 1}/{args.warmup_runs}"
            )

            for name, parser_instance in parsers.items():
                doc = parser_instance.parse(
                    args.pdf,
                    page_range=page_range,
                )
                validate_page_range(
                    doc,
                    args.start_page,
                    args.end_page,
                )

    # Measured runs. Alternate execution order to reduce
    # systematic ordering bias.
    all_metrics = {
        name: [] for name in parsers
    }

    print("\nRunning measured benchmarks...")

    parser_items = list(parsers.items())

    for run_number in range(args.runs):
        print(f"\nRun {run_number + 1}/{args.runs}")

        if run_number % 2 == 1:
            current_order = list(reversed(parser_items))
        else:
            current_order = parser_items

        for name, parser_instance in current_order:
            doc = parser_instance.parse(
                args.pdf,
                page_range=page_range,
            )

            validate_page_range(
                doc,
                args.start_page,
                args.end_page,
            )

            metrics = collect_metrics(doc, chunker)
            all_metrics[name].append(metrics)

            print(
                f"  {name:<10} "
                f"{metrics['parse_time_ms']:>10.2f} ms"
            )

    # Summarize all measured runs.
    summaries = {}

    for name, run_metrics in all_metrics.items():
        summaries[name] = summarize_runs(run_metrics)

        print_parser_summary(
            name,
            summaries[name],
            args.runs,
        )

        save_sample(
            name,
            summaries[name]["doc"],
            output_dir,
        )

    # Final comparison table.
    print(f"\n{'=' * 100}")
    print("BENCHMARK SUMMARY (MEDIAN TIMINGS)")
    print("=" * 100)

    print(
        f"{'Parser':<12}"
        f"{'Median ms':>13}"
        f"{'Min ms':>12}"
        f"{'Max ms':>12}"
        f"{'Pages/sec':>12}"
        f"{'Characters':>14}"
        f"{'Chunks':>9}"
        f"{'Tables':>9}"
    )

    for name, summary in summaries.items():
        print(
            f"{name:<12}"
            f"{summary['median_time_ms']:>13.2f}"
            f"{summary['min_time_ms']:>12.2f}"
            f"{summary['max_time_ms']:>12.2f}"
            f"{summary['median_pages_per_sec']:>12.2f}"
            f"{summary['total_chars']:>14,}"
            f"{summary['total_chunks']:>9}"
            f"{summary['table_chunks']:>9}"
        )

    pymupdf_time = summaries["pymupdf"]["median_time_ms"]
    docling_time = summaries["docling"]["median_time_ms"]

    if pymupdf_time > 0 and docling_time > 0:
        if docling_time >= pymupdf_time:
            speedup = docling_time / pymupdf_time
            print(
                f"\nPyMuPDF4LLM is {speedup:.2f}x faster "
                f"than Docling by median parse time."
            )
        else:
            speedup = pymupdf_time / docling_time
            print(
                f"\nDocling is {speedup:.2f}x faster "
                f"than PyMuPDF4LLM by median parse time."
            )

    print(
        "\nNote: Timings exclude warm-up runs. "
        "Character and chunk counts are from the final measured run."
    )


if __name__ == "__main__":
    main()