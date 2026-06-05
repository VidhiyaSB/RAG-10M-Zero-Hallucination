"""
Component 2: Hybrid Indexing (BM25 + FAISS Vector Index)
Builds both sparse and dense search indices from document chunks.
"""

import json
import pickle
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

import config


# ─────────────────────────────────────────────
# Embedding Model (Singleton)
# ─────────────────────────────────────────────
_embedding_model = None


def get_embedding_model() -> SentenceTransformer:
    """Load embedding model (cached singleton)."""
    global _embedding_model
    if _embedding_model is None:
        print(f"Loading embedding model: {config.EMBEDDING_MODEL}")
        _embedding_model = SentenceTransformer(config.EMBEDDING_MODEL)
    return _embedding_model


def embed_texts(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Embed a list of texts into dense vectors."""
    model = get_embedding_model()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    return np.array(embeddings, dtype=np.float32)


# ─────────────────────────────────────────────
# BM25 Index
# ─────────────────────────────────────────────
def tokenize_for_bm25(text: str) -> list[str]:
    """Simple whitespace + lowercase tokenizer for BM25."""
    return text.lower().split()


def build_bm25_index(chunks: list[dict]) -> BM25Okapi:
    """Build BM25 index from chunk texts."""
    print("Building BM25 index...")
    corpus = [tokenize_for_bm25(c["text"]) for c in chunks]
    bm25 = BM25Okapi(corpus)
    print(f"BM25 index built with {len(corpus)} documents.")
    return bm25


# ─────────────────────────────────────────────
# FAISS Vector Index (HNSW)
# ─────────────────────────────────────────────
def build_faiss_index(chunks: list[dict]) -> tuple[faiss.Index, np.ndarray]:
    """Build FAISS HNSW index from chunk embeddings."""
    print("Building FAISS HNSW vector index...")

    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)

    dim = embeddings.shape[1]
    n_chunks = len(chunks)

    # Use HNSW for fast ANN search (as per system design)
    # M=32 controls graph connectivity, efConstruction=200 controls build quality
    index = faiss.IndexHNSWFlat(dim, 32)
    index.hnsw.efConstruction = 200
    index.hnsw.efSearch = 128  # search-time quality

    index.add(embeddings)
    print(f"FAISS HNSW index built: {n_chunks} vectors, dim={dim}")

    return index, embeddings


# ─────────────────────────────────────────────
# Index Persistence
# ─────────────────────────────────────────────
def save_indices(
    bm25: BM25Okapi,
    faiss_index: faiss.Index,
    embeddings: np.ndarray,
    chunks: list[dict],
):
    """Save all indices and metadata to disk."""
    print("Saving indices to disk...")

    # BM25 index
    bm25_path = config.INDEX_DIR / "bm25_index.pkl"
    with open(bm25_path, "wb") as f:
        pickle.dump(bm25, f)

    # FAISS index
    faiss_path = str(config.INDEX_DIR / "faiss_hnsw.index")
    faiss.write_index(faiss_index, faiss_path)

    # Embeddings matrix
    emb_path = config.INDEX_DIR / "embeddings.npy"
    np.save(emb_path, embeddings)

    # Chunk metadata (for retrieval lookup)
    meta_path = config.INDEX_DIR / "chunk_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    print(f"Indices saved to {config.INDEX_DIR}")


def load_indices() -> tuple[BM25Okapi, faiss.Index, np.ndarray, list[dict]]:
    """Load all indices and metadata from disk."""
    print("Loading indices from disk...")

    # BM25
    bm25_path = config.INDEX_DIR / "bm25_index.pkl"
    with open(bm25_path, "rb") as f:
        bm25 = pickle.load(f)

    # FAISS
    faiss_path = str(config.INDEX_DIR / "faiss_hnsw.index")
    faiss_index = faiss.read_index(faiss_path)

    # Embeddings
    emb_path = config.INDEX_DIR / "embeddings.npy"
    embeddings = np.load(emb_path)

    # Chunk metadata
    meta_path = config.INDEX_DIR / "chunk_metadata.json"
    with open(meta_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"Loaded: BM25 ({len(chunks)} docs), FAISS ({faiss_index.ntotal} vectors)")
    return bm25, faiss_index, embeddings, chunks


def indices_exist() -> bool:
    """Check if saved indices exist on disk."""
    required = [
        config.INDEX_DIR / "bm25_index.pkl",
        config.INDEX_DIR / "faiss_hnsw.index",
        config.INDEX_DIR / "embeddings.npy",
        config.INDEX_DIR / "chunk_metadata.json",
    ]
    return all(f.exists() for f in required)


# ─────────────────────────────────────────────
# Full Indexing Pipeline
# ─────────────────────────────────────────────
def run_indexing_pipeline(chunks: list[dict]):
    """Build and save both BM25 and FAISS indices."""
    print("=" * 60)
    print("STAGE 2: BUILDING HYBRID INDICES")
    print("=" * 60)

    bm25 = build_bm25_index(chunks)
    faiss_index, embeddings = build_faiss_index(chunks)
    save_indices(bm25, faiss_index, embeddings, chunks)

    print("=" * 60)
    return bm25, faiss_index, embeddings


if __name__ == "__main__":
    # Load chunks from ingestion output
    chunks_path = config.DATA_DIR / "chunks.json"
    if not chunks_path.exists():
        print("No chunks found. Run ingest.py first.")
    else:
        with open(chunks_path, "r", encoding="utf-8") as f:
            chunks = json.load(f)
        run_indexing_pipeline(chunks)
