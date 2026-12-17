from __future__ import annotations

import argparse
import difflib
import html
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag_engine.ingestion.docling_parser import DoclingParser
from rag_engine.ingestion.pymupdf_parser import PyMuPDFParser

DESCRIPTION_THRESHOLD = 0.80


# ---------------------------------------------------------------------------
# Text normalization
# ---------------------------------------------------------------------------

def normalize_text(value: str) -> str:
    """Normalize Markdown text for case-insensitive matching."""
    value = html.unescape(value)
    value = value.replace("\\_", "_")
    value = value.replace("\\*", "*")
    value = value.replace("<br>", " ")
    value = value.replace("<br/>", " ")
    value = value.replace("<br />", " ")
    value = re.sub(r"`", "", value)
    value = re.sub(r"\*\*", "", value)
    value = re.sub(r"\*", "", value)
    value = re.sub(r"<[^>]+>", "", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip().casefold()


def normalize_for_similarity(value: str) -> str:
    """Normalize text for approximate description comparison."""
    value = normalize_text(value)
    value = re.sub(r"[^a-z0-9_ ]", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def similarity_score(expected: str, actual: str) -> float:
    """
    Calculate a similarity score between 0 and 1.

    Combines sequence similarity and token overlap. This is more tolerant
    of minor formatting and word-order differences than exact matching.
    """
    expected_normalized = normalize_for_similarity(expected)
    actual_normalized = normalize_for_similarity(actual)

    if not expected_normalized or not actual_normalized:
        return 0.0

    sequence_score = difflib.SequenceMatcher(
        None,
        expected_normalized,
        actual_normalized,
    ).ratio()

    expected_tokens = set(expected_normalized.split())
    actual_tokens = set(actual_normalized.split())

    if not expected_tokens:
        token_score = 0.0
    else:
        token_score = (
            len(expected_tokens & actual_tokens)
            / len(expected_tokens)
        )

    return round((sequence_score + token_score) / 2, 4)


# ---------------------------------------------------------------------------
# Markdown table extraction
# ---------------------------------------------------------------------------

def split_markdown_row(line: str) -> list[str] | None:
    """Split a Markdown pipe table row into cells."""
    stripped = line.strip()

    if not stripped.startswith("|") or not stripped.endswith("|"):
        return None

    return [
        cell.strip()
        for cell in stripped.strip("|").split("|")
    ]


def is_separator_row(cells: list[str]) -> bool:
    """Return True for Markdown table separator rows."""
    return bool(cells) and all(
        re.fullmatch(r":?-{3,}:?", cell.replace(" ", ""))
        for cell in cells
    )


def is_table_header(cells: list[str]) -> bool:
    """Identify a register table header."""
    normalized = [normalize_text(cell) for cell in cells]
    return "name" in normalized and "bit" in normalized


def get_page_markdown(
    parsed_document: Any,
    page_number: int,
) -> str | None:
    """Return Markdown for a specific 1-indexed page."""
    for page in parsed_document.pages:
        if page.page_number == page_number:
            return page.markdown

    return None


def get_table_rows(markdown: str) -> list[list[str]]:
    """Extract Markdown table rows, excluding headers and separators."""
    rows: list[list[str]] = []
    in_table = False

    for line in markdown.splitlines():
        cells = split_markdown_row(line)

        if cells is None:
            if in_table:
                in_table = False
            continue

        if is_separator_row(cells):
            continue

        if is_table_header(cells):
            in_table = True
            continue

        if in_table:
            rows.append(cells)

    return rows


# ---------------------------------------------------------------------------
# Structured register and field matching
# ---------------------------------------------------------------------------

def row_contains(row: list[str], expected: str) -> bool:
    """Check whether an exact normalized cell matches an expected value."""
    expected_normalized = normalize_text(expected)

    return any(
        normalize_text(cell) == expected_normalized
        for cell in row
    )


def find_register_row(
    rows: list[list[str]],
    register: str,
    address: str,
) -> list[str] | None:
    """Find the row containing both the register name and its address."""
    for row in rows:
        if row_contains(row, register) and row_contains(row, address):
            return row

    return None


def find_field_row(
    rows: list[list[str]],
    field: dict[str, str],
) -> list[str] | None:
    """
    Find one row containing the expected field name, bit position,
    and reset value.
    """
    required_values = [
        field["name"],
        field["bit_position"],
        field["reset"],
    ]

    for row in rows:
        if all(row_contains(row, value) for value in required_values):
            return row

    return None


def evaluate_description(
    expected_description: str,
    matched_row: list[str] | None,
) -> dict[str, Any]:
    """Compare an expected description with extracted description cells."""
    if matched_row is None:
        return {
            "evaluated": True,
            "passed": False,
            "score": 0.0,
            "matched_text": None,
        }

    # Typical register tables contain:
    # Name | Bits | Access | Reset | Description
    #
    # Description begins after the first four columns.
    description_cells = matched_row[4:]

    actual_description = " ".join(
        cell.strip()
        for cell in description_cells
        if cell.strip()
    )

    score = similarity_score(
        expected_description,
        actual_description,
    )

    return {
        "evaluated": True,
        "passed": score >= DESCRIPTION_THRESHOLD,
        "score": score,
        "matched_text": actual_description or None,
    }

# ---------------------------------------------------------------------------
# Table integrity and duplicate detection
# ---------------------------------------------------------------------------

def normalized_row(row: list[str]) -> tuple[str, ...]:
    return tuple(normalize_text(cell) for cell in row)


def evaluate_table_integrity(
    rows: list[list[str]],
) -> dict[str, Any]:
    """
    Evaluate table consistency.

    Checks:
    - Number of extracted rows.
    - Number of rows with consistent column counts.
    - Duplicate rows.
    - Repeated non-empty cells within individual rows.
    """
    if not rows:
        return {
            "row_count": 0,
            "column_count": 0,
            "consistent_rows": 0,
            "inconsistent_rows": 0,
            "duplicate_rows": 0,
            "repeated_cells": 0,
            "structure_score": 0.0,
        }

    column_counts = Counter(len(row) for row in rows)
    expected_column_count = column_counts.most_common(1)[0][0]

    consistent_rows = sum(
        1 for row in rows
        if len(row) == expected_column_count
    )

    inconsistent_rows = len(rows) - consistent_rows

    normalized_rows = [
        normalized_row(row)
        for row in rows
    ]

    row_counts = Counter(normalized_rows)

    duplicate_rows = sum(
        count - 1
        for count in row_counts.values()
        if count > 1
    )

    repeated_cells = 0

    for row in rows:
        normalized_cells = [
            normalize_text(cell)
            for cell in row
            if normalize_text(cell)
        ]

        cell_counts = Counter(normalized_cells)

        repeated_cells += sum(
            count - 1
            for count in cell_counts.values()
            if count > 1
        )

    structure_score = (
        consistent_rows / len(rows)
        if rows
        else 0.0
    )

    return {
        "row_count": len(rows),
        "column_count": expected_column_count,
        "consistent_rows": consistent_rows,
        "inconsistent_rows": inconsistent_rows,
        "duplicate_rows": duplicate_rows,
        "repeated_cells": repeated_cells,
        "structure_score": round(structure_score, 4),
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_structured_check(
    parsed_document: Any,
    check: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate one register and its expected field rows."""
    page_number = int(check["page"])
    markdown = get_page_markdown(parsed_document, page_number)

    result: dict[str, Any] = {
        "label": check["label"],
        "page": page_number,
        "register": check["register"],
        "address": check["address"],
        "page_found": markdown is not None,
        "register_row_found": False,
        "fields": [],
        "passed": False,
    }

    if markdown is None:
        return result

    rows = get_table_rows(markdown)

    register_row = find_register_row(
        rows=rows,
        register=check["register"],
        address=check["address"],
    )

    result["register_row_found"] = register_row is not None
    result["register_row"] = register_row

    for expected_field in check.get("fields", []):
        matched_row = find_field_row(rows, expected_field)

        field_result: dict[str, Any] = {
            "name": expected_field["name"],
            "bit_position": expected_field["bit_position"],
            "reset": expected_field["reset"],
            "same_row_match": matched_row is not None,
            "matched_row": matched_row,
        }

        expected_description = expected_field.get("description")

        if expected_description:
            field_result["description"] = evaluate_description(
                expected_description,
                matched_row,
            )
        else:
            field_result["description"] = {
                "evaluated": False,
                "passed": None,
                "score": None,
                "matched_text": None,
            }

        result["fields"].append(field_result)

    fields_passed = all(
        field_result["same_row_match"]
        for field_result in result["fields"]
    )

    result["passed"] = (
        result["page_found"]
        and result["register_row_found"]
        and fields_passed
    )

    result["table_integrity"] = evaluate_table_integrity(rows)

    return result


def evaluate_checks(
    parsed_document: Any,
    checks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        evaluate_structured_check(parsed_document, check)
        for check in checks
    ]


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def save_markdown(parsed_document: Any, output_path: Path) -> None:
    """Save parsed pages with explicit page boundaries."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sections: list[str] = []

    for page in parsed_document.pages:
        sections.append(
            f"<!-- PAGE {page.page_number} -->\n\n{page.markdown}"
        )

    output_path.write_text(
        "\n\n".join(sections),
        encoding="utf-8",
    )


def build_report(
    parser_name: str,
    parsed_document: Any,
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a comprehensive extraction-quality report."""
    checks_passed = sum(
        1 for result in results
        if result["passed"]
    )

    all_fields = [
        field
        for result in results
        for field in result["fields"]
    ]

    description_checks = [
        field["description"]
        for field in all_fields
        if field["description"]["evaluated"]
    ]

    descriptions_passed = sum(
        1 for description in description_checks
        if description["passed"]
    )

    description_scores = [
        description["score"]
        for description in description_checks
    ]

    evaluated_tables = [
        result["table_integrity"]
        for result in results
        if "table_integrity" in result
    ]

    total_rows = sum(
        table["row_count"]
        for table in evaluated_tables
    )

    total_duplicate_rows = sum(
        table["duplicate_rows"]
        for table in evaluated_tables
    )

    total_repeated_cells = sum(
        table["repeated_cells"]
        for table in evaluated_tables
    )

    total_consistent_rows = sum(
        table["consistent_rows"]
        for table in evaluated_tables
    )

    table_structure_score = (
        total_consistent_rows / total_rows
        if total_rows
        else 0.0
    )

    average_description_score = (
        sum(description_scores) / len(description_scores)
        if description_scores
        else None
    )

    return {
        "parser": parser_name,
        "parse_time_ms": parsed_document.parse_time_ms,
        "page_count": len(parsed_document.pages),
        "character_count": sum(
            page.char_count
            for page in parsed_document.pages
        ),
        "checks_passed": checks_passed,
        "checks_total": len(results),
        "structured_accuracy": (
            round(checks_passed / len(results), 4)
            if results
            else 0.0
        ),
        "description_checks_passed": descriptions_passed,
        "description_checks_total": len(description_checks),
        "description_accuracy": (
            round(
                descriptions_passed / len(description_checks),
                4,
            )
            if description_checks
            else None
        ),
        "average_description_similarity": (
            round(average_description_score, 4)
            if average_description_score is not None
            else None
        ),
        "table_integrity": {
            "total_rows": total_rows,
            "consistent_rows": total_consistent_rows,
            "structure_score": round(table_structure_score, 4),
            "duplicate_rows": total_duplicate_rows,
            "repeated_cells": total_repeated_cells,
        },
        "checks": results,
    }


def format_markdown_report(
    reports: list[dict[str, Any]],
) -> str:
    """Generate a human-readable comparison report."""
    lines = [
        "# Extraction Quality Report",
        "",
        "## Parser Comparison",
        "",
        (
            "| Parser | Parse time (ms) | Pages | Characters | "
            "Structured checks | Description accuracy | "
            "Table structure | Duplicate rows |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for report in reports:
        description_accuracy = report["description_accuracy"]

        description_display = (
            f"{description_accuracy:.1%}"
            if description_accuracy is not None
            else "N/A"
        )

        table_score = report["table_integrity"]["structure_score"]

        lines.append(
            f"| {report['parser']} "
            f"| {report['parse_time_ms']:.2f} "
            f"| {report['page_count']} "
            f"| {report['character_count']} "
            f"| {report['checks_passed']}/{report['checks_total']} "
            f"| {description_display} "
            f"| {table_score:.1%} "
            f"| {report['table_integrity']['duplicate_rows']} |"
        )

    for report in reports:
        table = report["table_integrity"]

        lines.extend([
            "",
            f"## {report['parser']}",
            "",
            "### Summary",
            "",
            f"- Parse time: {report['parse_time_ms']:.2f} ms",
            f"- Extracted pages: {report['page_count']}",
            f"- Extracted characters: {report['character_count']}",
            (
                f"- Structured checks: "
                f"{report['checks_passed']}/{report['checks_total']}"
            ),
            (
                f"- Structured accuracy: "
                f"{report['structured_accuracy']:.1%}"
            ),
            (
                f"- Description checks: "
                f"{report['description_checks_passed']}/"
                f"{report['description_checks_total']}"
            ),
            (
                f"- Average description similarity: "
                f"{report['average_description_similarity']}"
            ),
            (
                f"- Table structure score: "
                f"{table['structure_score']:.1%}"
            ),
            f"- Duplicate rows: {table['duplicate_rows']}",
            f"- Repeated cells: {table['repeated_cells']}",
            "",
        ])

        for check in report["checks"]:
            status = "PASS" if check["passed"] else "FAIL"

            lines.append(
                f"### {status}: {check['label']} "
                f"(page {check['page']})"
            )

            lines.append(
                f"- Register row found: {check['register_row_found']}"
            )

            if check.get("register_row"):
                lines.append(
                    f"- Register row: "
                    f"`{' | '.join(check['register_row'])}`"
                )

            for field in check["fields"]:
                field_status = (
                    "PASS" if field["same_row_match"] else "FAIL"
                )

                lines.append(
                    f"- {field_status}: `{field['name']}` "
                    f"(bit `{field['bit_position']}`, "
                    f"reset `{field['reset']}`)"
                )

                if field["matched_row"]:
                    lines.append(
                        f"  - Matched row: "
                        f"`{' | '.join(field['matched_row'])}`"
                    )

                description = field["description"]

                if description["evaluated"]:
                    description_status = (
                        "PASS"
                        if description["passed"]
                        else "WARN"
                    )

                    lines.append(
                        f"  - Description {description_status}: "
                        f"similarity `{description['score']:.2f}`"
                    )

                    lines.append(
                        f"  - Extracted description: "
                        f"`{description['matched_text']}`"
                    )

            if "table_integrity" in check:
                integrity = check["table_integrity"]

                lines.append(
                    f"- Table rows: {integrity['row_count']}"
                )
                lines.append(
                    f"- Inconsistent rows: "
                    f"{integrity['inconsistent_rows']}"
                )
                lines.append(
                    f"- Duplicate rows: {integrity['duplicate_rows']}"
                )
                lines.append(
                    f"- Repeated cells: {integrity['repeated_cells']}"
                )

            lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare PDF extraction quality across parsers."
    )

    parser.add_argument(
        "--pdf",
        type=Path,
        required=True,
        help="Path to the source PDF.",
    )

    parser.add_argument(
        "--start-page",
        type=int,
        required=True,
        help="Inclusive 1-indexed first page.",
    )

    parser.add_argument(
        "--end-page",
        type=int,
        required=True,
        help="Inclusive 1-indexed last page.",
    )

    parser.add_argument(
        "--expectations",
        type=Path,
        default=(
            PROJECT_ROOT
            / "eval"
            / "fixtures"
            / "bmi270_register_expectations.json"
        ),
        help="JSON file containing expected register data.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            PROJECT_ROOT
            / "eval"
            / "outputs"
            / "extraction_quality"
        ),
        help="Directory for Markdown and report outputs.",
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_arguments()

    if not args.pdf.is_file():
        raise FileNotFoundError(f"PDF not found: {args.pdf}")

    if not args.expectations.is_file():
        raise FileNotFoundError(
            f"Expectations file not found: {args.expectations}"
        )

    if args.start_page < 1 or args.end_page < args.start_page:
        raise ValueError("Invalid page range.")

    expectations = json.loads(
        args.expectations.read_text(encoding="utf-8")
    )

    checks = expectations["checks"]
    page_range = (args.start_page, args.end_page)

    print(f"PDF: {args.pdf}")
    print(f"Pages: {args.start_page}-{args.end_page}")
    print(f"Expected checks: {len(checks)}")

    parsers = [
        ("pymupdf", PyMuPDFParser()),
        ("docling", DoclingParser()),
    ]

    reports: list[dict[str, Any]] = []

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for parser_name, parser in parsers:
        print(f"\nRunning {parser_name}...")

        parsed_document = parser.parse(
            args.pdf,
            page_range=page_range,
        )

        markdown_path = args.output_dir / f"{parser_name}.md"
        save_markdown(parsed_document, markdown_path)

        results = evaluate_checks(parsed_document, checks)

        report = build_report(
            parser_name,
            parsed_document,
            results,
        )

        reports.append(report)

        print(f"  Parse time: {report['parse_time_ms']:.2f} ms")
        print(f"  Pages: {report['page_count']}")
        print(f"  Characters: {report['character_count']}")

        print(
            f"  Structured checks: "
            f"{report['checks_passed']}/{report['checks_total']}"
        )

        print(
            f"  Description accuracy: "
            f"{report['description_accuracy']}"
        )

        print(
            f"  Table structure: "
            f"{report['table_integrity']['structure_score']:.1%}"
        )

        print(
            f"  Duplicate rows: "
            f"{report['table_integrity']['duplicate_rows']}"
        )

        print(f"  Markdown: {markdown_path}")

        for check_result in results:
            status = "PASS" if check_result["passed"] else "FAIL"

            print(
                f"    [{status}] {check_result['label']}"
            )

            for field in check_result["fields"]:
                field_status = (
                    "PASS"
                    if field["same_row_match"]
                    else "FAIL"
                )

                print(
                    f"      [{field_status}] {field['name']} "
                    f"(bit={field['bit_position']}, "
                    f"reset={field['reset']})"
                )

                description = field["description"]

                if description["evaluated"]:
                    description_status = (
                        "PASS"
                        if description["passed"]
                        else "WARN"
                    )

                    print(
                        f"        [DESCRIPTION {description_status}] "
                        f"score={description['score']:.2f}"
                    )

    report_json_path = args.output_dir / "report.json"
    report_markdown_path = args.output_dir / "report.md"

    report_json_path.write_text(
        json.dumps(reports, indent=2),
        encoding="utf-8",
    )

    report_markdown_path.write_text(
        format_markdown_report(reports),
        encoding="utf-8",
    )

    print("\nReports saved:")
    print(f"  {report_markdown_path}")
    print(f"  {report_json_path}")

    # Preserve the original strict exit behavior:
    # structured register and field failures cause a non-zero exit.
    if any(
        report["checks_passed"] != report["checks_total"]
        for report in reports
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()