import argparse
import json
import sys
import time
from pathlib import Path
from statistics import mean, median

# Allow imports from src/rag_engine when running from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_engine.core.config import get_settings
from rag_engine.retrieval.bm25_index import BM25Index
from rag_engine.retrieval.hybrid import HybridRetriever
from rag_engine.retrieval.reranker import Reranker
from rag_engine.retrieval.vector_store import DenseVectorStore

DATASET_PATH = PROJECT_ROOT / "eval" / "golden_dataset.json"
TOP_K = 5


def resolve_project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_dataset():
    with DATASET_PATH.open("r", encoding="utf-8") as file:
        cases = json.load(file)

    if not isinstance(cases, list) or not cases:
        raise ValueError("golden_dataset.json must contain a non-empty JSON list.")

    for case in cases:
        if "query" not in case or "answerable" not in case:
            raise ValueError(
                f"Each test case needs 'query' and 'answerable': {case}"
            )

        if case["answerable"]:
            required = {
                "expected_filename",
                "expected_page",
                "expected_keywords",
            }
            missing = required - case.keys()
            if missing:
                raise ValueError(
                    f"Answerable case {case.get('id')} is missing: {missing}"
                )

    return cases


def get_chunk(result):
    """Accept either RetrievedChunk or DocumentChunk."""
    return result.chunk if hasattr(result, "chunk") else result


def is_relevant(result, case):
    chunk = get_chunk(result)

    expected_filename = Path(case["expected_filename"]).name.lower()
    actual_filename = Path(chunk.filename).name.lower()

    return (
        actual_filename == expected_filename
        and chunk.page_number == int(case["expected_page"])
    )


def keyword_coverage(result, case):
    """Fraction of expected keywords found in the retrieved chunk."""
    chunk = get_chunk(result)
    content = chunk.content.lower()

    keywords = case.get("expected_keywords", [])
    if not keywords:
        return 0.0

    matches = sum(1 for keyword in keywords if keyword.lower() in content)
    return matches / len(keywords)


def find_expected_rank(results, case):
    """Return 1-based rank of first matching page in results, or None."""
    for rank, result in enumerate(results, start=1):
        if is_relevant(result, case):
            return rank
    return None


def reciprocal_rank(results, case):
    rank = find_expected_rank(results, case)
    return 1.0 / rank if rank is not None else 0.0


def warmup_pipeline(retriever, reranker, query):
    """Run one unmeasured pass per component to eliminate cold-start bias."""
    retriever.search(query, mode="dense")
    hybrid_candidates = retriever.search(query, mode="hybrid")
    if hybrid_candidates:
        reranker.rerank(query, hybrid_candidates)


def evaluate_configuration(cases, retriever, mode, reranker=None):
    recall_scores = []
    reciprocal_ranks = []
    refusal_correct = []
    latencies = []
    keyword_scores = []
    per_case = []

    for index, case in enumerate(cases, start=1):
        case_id = case.get("id") or f"CASE-{index:03d}"
        query = case["query"]
        answerable = case["answerable"]
        default_category = "answerable" if answerable else "unanswerable"
        category = case.get("category") or default_category

        start = time.perf_counter()

        # Time only retrieval (+ reranking when enabled).
        if reranker is None:
            results = retriever.search(query, mode=mode)
            confident = bool(results)
        else:
            candidates = retriever.search(query, mode=mode)
            results, confident = reranker.rerank(query, candidates)

        elapsed_ms = (time.perf_counter() - start) * 1000
        latencies.append(elapsed_ms)

        # Confidence gate prediction:
        # confident=True means the pipeline would answer.
        predicted_answerable = bool(confident)
        refusal_correct.append(predicted_answerable == answerable)

        top_rerank_score = (
            results[0].rerank_score
            if reranker is not None and results
            else None
        )

        if answerable:
            top_results = results[:TOP_K]
            rank_in_results = find_expected_rank(results, case)

            found = any(is_relevant(result, case) for result in top_results)
            recall_hit = 1.0 if found else 0.0
            rr_value = reciprocal_rank(top_results, case)

            recall_scores.append(recall_hit)
            reciprocal_ranks.append(rr_value)

            # Supplemental diagnostic: keyword coverage of the first
            # retrieved chunk from the expected filename/page.
            matching = [
                result for result in top_results
                if is_relevant(result, case)
            ]
            if matching:
                keyword_scores.append(keyword_coverage(matching[0], case))
            else:
                keyword_scores.append(0.0)
        else:
            rank_in_results = None
            recall_hit = None
            rr_value = None

        per_case.append(
            {
                "case_id": case_id,
                "category": category,
                "query": query,
                "answerable": answerable,
                "rank": rank_in_results,
                "recall_hit": recall_hit,
                "rr": rr_value,
                "top_rerank_score": top_rerank_score,
                "is_confident": predicted_answerable,
                "refused": not predicted_answerable,
            }
        )

    return {
        "recall": mean(recall_scores) if recall_scores else 0.0,
        "mrr": mean(reciprocal_ranks) if reciprocal_ranks else 0.0,
        "refusal_accuracy": mean(refusal_correct) if refusal_correct else 0.0,
        "mean_latency": mean(latencies) if latencies else 0.0,
        "median_latency": median(latencies) if latencies else 0.0,
        "keyword_coverage": mean(keyword_scores) if keyword_scores else 0.0,
        "per_case": per_case,
    }


def format_rank(answerable, rank):
    if not answerable:
        return "N/A"
    return str(rank) if rank is not None else "MISS"


def truncate_query(query, max_len=42):
    if len(query) <= max_len:
        return query
    return query[: max_len - 3] + "..."


def print_markdown_table(results):
    print()
    print(
        "| Pipeline Mode | Recall@5 | MRR | Refusal Accuracy "
        "| Mean Latency (ms) | Median Latency (ms) |"
    )
    print("|---|---:|---:|---:|---:|---:|")

    for name, metrics in results.items():
        print(
            f"| {name} "
            f"| {metrics['recall']:.3f} "
            f"| {metrics['mrr']:.3f} "
            f"| {metrics['refusal_accuracy']:.3f} "
            f"| {metrics['mean_latency']:.2f} "
            f"| {metrics['median_latency']:.2f} |"
        )

    print()


def print_category_breakdown(all_results):
    dense_cases = [
        r for r in all_results["Dense Only (ChromaDB)"]["per_case"]
        if r["answerable"]
    ]
    hybrid_cases = [
        r for r in all_results["Hybrid (ChromaDB + BM25 + RRF)"]["per_case"]
        if r["answerable"]
    ]
    rerank_cases = [
        r for r in all_results["Hybrid + BGE-Reranker Gate"]["per_case"]
        if r["answerable"]
    ]

    categories = list(dict.fromkeys(r["category"] for r in dense_cases))
    if len(categories) <= 1:
        return

    def _cat_metrics(rows, cat):
        subset = [r for r in rows if r["category"] == cat]
        return (
            len(subset),
            mean(r["recall_hit"] for r in subset),
            mean(r["rr"] for r in subset),
        )

    print("\n### Per-Category Answerable Breakdown (Recall@5 / MRR)")
    print(
        "| Category | Cases | Dense R@5 / MRR | Hybrid R@5 / MRR "
        "| Hybrid+Rerank R@5 / MRR |"
    )
    print("|---|---:|---:|---:|---:|")

    for cat in categories:
        count, d_rec, d_mrr = _cat_metrics(dense_cases, cat)
        _, h_rec, h_mrr = _cat_metrics(hybrid_cases, cat)
        _, r_rec, r_mrr = _cat_metrics(rerank_cases, cat)
        print(
            f"| {cat} | {count} "
            f"| {d_rec:.3f} / {d_mrr:.3f} "
            f"| {h_rec:.3f} / {h_mrr:.3f} "
            f"| {r_rec:.3f} / {r_mrr:.3f} |"
        )


def build_diagnostic_rows(all_results):
    dense_cases = all_results["Dense Only (ChromaDB)"]["per_case"]
    hybrid_cases = all_results["Hybrid (ChromaDB + BM25 + RRF)"]["per_case"]
    reranked_cases = all_results["Hybrid + BGE-Reranker Gate"]["per_case"]

    rows = []
    for dense_row, hybrid_row, reranked_row in zip(
        dense_cases,
        hybrid_cases,
        reranked_cases,
    ):
        answerable = reranked_row["answerable"]
        rows.append(
            {
                "case_id": reranked_row["case_id"],
                "category": reranked_row["category"],
                "query": reranked_row["query"],
                "answerable": answerable,
                "dense_rank": format_rank(answerable, dense_row["rank"]),
                "hybrid_rank": format_rank(answerable, hybrid_row["rank"]),
                "reranked_rank": format_rank(answerable, reranked_row["rank"]),
                "top_rerank_score": reranked_row["top_rerank_score"],
                "is_confident": reranked_row["is_confident"],
                "refused": reranked_row["refused"],
            }
        )
    return rows


def print_diagnostic_table(rows):
    print("\n### Per-Query Diagnostic Table")
    print(
        "Note: `dense_rank` and `hybrid_rank` are within top-20 retrieved "
        "candidates (Recall@5/MRR evaluate top-5); `reranked_rank` is within "
        "top-5 reranked results.\n"
    )
    print(
        "| Case ID | Category | Query | Answerable | Dense Rank | Hybrid Rank "
        "| Reranked Rank | Top Rerank Score | Confident | Refused |"
    )
    print("|---|---|---|---|---:|---:|---:|---:|---|---|")

    for row in rows:
        score_str = (
            f"{row['top_rerank_score']:.4f}"
            if row["top_rerank_score"] is not None
            else "N/A"
        )
        print(
            f"| {row['case_id']} "
            f"| {row['category']} "
            f"| {truncate_query(row['query'])} "
            f"| {row['answerable']} "
            f"| {row['dense_rank']} "
            f"| {row['hybrid_rank']} "
            f"| {row['reranked_rank']} "
            f"| {score_str} "
            f"| {row['is_confident']} "
            f"| {row['refused']} |"
        )


def print_calibration_summary(rows, threshold):
    answerable_rows = [
        row for row in rows
        if row["answerable"] and row["top_rerank_score"] is not None
    ]
    trap_rows = [
        row for row in rows
        if not row["answerable"] and row["top_rerank_score"] is not None
    ]

    if not answerable_rows or not trap_rows:
        return

    ood_scores = [
        row["top_rerank_score"]
        for row in trap_rows
        if row["category"] == "trap_ood"
    ]
    in_domain_scores = [
        row["top_rerank_score"]
        for row in trap_rows
        if row["category"] == "trap_in_domain"
    ]

    max_ood = f"{max(ood_scores):.4f}" if ood_scores else "N/A"
    max_in_domain = (
        f"{max(in_domain_scores):.4f}" if in_domain_scores else "N/A"
    )
    max_all_traps = max(row["top_rerank_score"] for row in trap_rows)
    min_ans = min(row["top_rerank_score"] for row in answerable_rows)
    gap = min_ans - max_all_traps

    false_positives = sum(1 for row in trap_rows if row["is_confident"])
    false_negatives = sum(
        1 for row in answerable_rows if not row["is_confident"]
    )

    print("\n### Calibration Summary")
    print(
        f"Max trap_ood score: {max_ood} | "
        f"Max trap_in_domain score: {max_in_domain} | "
        f"Min answerable score: {min_ans:.4f} | "
        f"Gap: {gap:+.4f}"
    )
    print(
        f"At threshold {threshold:.4f}: "
        f"False Positives (traps accepted) = {false_positives}/{len(trap_rows)} | "
        f"False Negatives (answerable rejected) = "
        f"{false_negatives}/{len(answerable_rows)}"
    )

    if min_ans > max_all_traps:
        midpoint = (max_all_traps + min_ans) / 2.0
        print(
            f"Distributions are cleanly separable; suggested midpoint threshold: "
            f"{midpoint:.4f} (active threshold: {threshold:.4f})."
        )
    else:
        print(
            f"Distributions overlap (min answerable <= max traps); "
            f"not cleanly separable (active threshold: {threshold:.4f})."
        )


def parse_args(default_threshold):
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark Dense, Hybrid, and Hybrid + BGE-Reranker retrieval."
        )
    )
    parser.add_argument(
        "--rerank-threshold",
        type=float,
        default=default_threshold,
        help=(
            "Confidence threshold in [0.0, 1.0] for the BGE reranker gate "
            f"(default: {default_threshold})."
        ),
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-category breakdown and per-query diagnostic table.",
    )
    args = parser.parse_args()
    if not 0.0 <= args.rerank_threshold <= 1.0:
        parser.error("--rerank-threshold must be between 0.0 and 1.0")
    return args


def main():
    settings = get_settings()
    args = parse_args(settings.rerank_threshold)
    cases = load_dataset()

    answerable_count = sum(1 for case in cases if case["answerable"])
    unanswerable_count = len(cases) - answerable_count
    chroma_path = resolve_project_path(settings.chroma_dir)
    bm25_path = resolve_project_path(settings.bm25_index_path)

    print(f"Loaded {len(cases)} benchmark cases")
    print(f"  Answerable:   {answerable_count}")
    print(f"  Unanswerable: {unanswerable_count}")
    print(f"  Rerank threshold: {args.rerank_threshold:.4f}")

    print("\nLoading ChromaDB...")
    dense_store = DenseVectorStore(
        path=chroma_path,
        collection_name=settings.chroma_collection_name,
        ollama_base_url=settings.ollama_base_url,
        embedding_model=settings.embedding_model,
    )

    print("Loading BM25...")
    sparse_index = BM25Index(index_path=bm25_path)

    retriever = HybridRetriever(
        dense_store=dense_store,
        sparse_index=sparse_index,
        rrf_k=settings.rrf_k,
        w_dense=settings.w_dense,
        w_sparse=settings.w_sparse,
        dense_top_k=settings.dense_top_k,
        sparse_top_k=settings.sparse_top_k,
        top_k=settings.hybrid_top_k,
    )

    print("Loading BGE reranker...")
    reranker = Reranker(
        model_name=settings.reranker_model,
        threshold=args.rerank_threshold,
        top_n=settings.rerank_top_n,
    )

    warmup_query = next(
        (case["query"] for case in cases if case["answerable"]),
        cases[0]["query"],
    )
    print("\nRunning unmeasured warm-up (dense, hybrid, reranker)...")
    warmup_pipeline(retriever, reranker, warmup_query)

    configurations = [
        ("Dense Only (ChromaDB)", "dense", None),
        ("Hybrid (ChromaDB + BM25 + RRF)", "hybrid", None),
        ("Hybrid + BGE-Reranker Gate", "hybrid", reranker),
    ]

    all_results = {}

    for name, mode, active_reranker in configurations:
        print(f"\nRunning: {name}")

        metrics = evaluate_configuration(
            cases=cases,
            retriever=retriever,
            mode=mode,
            reranker=active_reranker,
        )

        all_results[name] = metrics

        print(
            f"  Recall@5: {metrics['recall']:.3f} | "
            f"MRR: {metrics['mrr']:.3f} | "
            f"Refusal Accuracy: {metrics['refusal_accuracy']:.3f} | "
            f"Mean: {metrics['mean_latency']:.2f} ms | "
            f"Median: {metrics['median_latency']:.2f} ms"
        )

    print("\n## RAG Retrieval Benchmark")
    print_markdown_table(all_results)

    print("### Additional diagnostic")
    for name, metrics in all_results.items():
        print(
            f"- {name}: expected-page keyword coverage = "
            f"{metrics['keyword_coverage']:.3f}"
        )

    print_category_breakdown(all_results)

    diagnostic_rows = build_diagnostic_rows(all_results)
    if args.verbose:
        print_diagnostic_table(diagnostic_rows)

    print_calibration_summary(diagnostic_rows, args.rerank_threshold)


if __name__ == "__main__":
    main()