import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_engine.retrieval.bm25_index import BM25Index
from rag_engine.retrieval.hybrid import HybridRetriever
from rag_engine.retrieval.vector_store import DenseVectorStore

dense_store = DenseVectorStore(
    path=str(PROJECT_ROOT / "data" / "chroma"),
    collection_name="document_chunks",
)

sparse_index = BM25Index(
    index_path=str(PROJECT_ROOT / "data" / "index" / "bm25_chunks.json")
)

retriever = HybridRetriever(
    dense_store=dense_store,
    sparse_index=sparse_index,
    candidate_k=20,
    top_k=20,
)

# query = "What is the I2C address and chip ID register of the BMI270?"
# query = "How does the deep-sleep wake sequence work?"
# query = "What are the BMI270 I2C slave addresses?"
# query = "What are the BMI270 I2C slave addresses and how is the SA0 pin used?"
# query = "Explain the BMI270 suspend mode, low power mode, and how the device wakes up."
# query = "What is the default BMI270 I2C address and how does the SA0 pin affect it?"
query = "What are the BMI270 suspend, configuration, and low power modes?"

print("\n--- DENSE RESULTS ---")
for result in retriever.search(query, mode="dense")[:5]:
    chunk = result.chunk if hasattr(result, "chunk") else result
    print(
        f"File: {chunk.filename} | "
        f"Page: {chunk.page_number} | "
        f"Section: {chunk.section_header}"
    )
    print(chunk.content[:250].replace("\n", " "))
    print("-" * 60)

print("\n--- HYBRID RESULTS ---")
for result in retriever.search(query, mode="hybrid")[:5]:
    chunk = result.chunk if hasattr(result, "chunk") else result
    print(
        f"File: {chunk.filename} | "
        f"Page: {chunk.page_number} | "
        f"Section: {chunk.section_header}"
    )
    print(chunk.content[:1200].replace("\n", " "))
    print("-" * 60)
