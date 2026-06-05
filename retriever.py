"""
Components 2 & 3: Hybrid Retrieval + RRF Fusion + Cross-Encoder Reranking
Handles BM25 search, vector ANN search, reciprocal rank fusion, and reranking.
"""

import numpy as np
from sentence_transformers import CrossEncoder

import config
from indexer import get_embedding_model, tokenize_for_bm25


# ─────────────────────────────────────────────
# Reranker Model (Singleton)
# ─────────────────────────────────────────────
_reranker_model = None


def get_reranker_model() -> CrossEncoder:
    """Load the Cross-Encoder reranker model (cached singleton)."""
    global _reranker_model
    if _reranker_model is None:
        print(f"Loading reranker model: {config.RERANKER_MODEL}")
        _reranker_model = CrossEncoder(config.RERANKER_MODEL)
    return _reranker_model


# ─────────────────────────────────────────────
# BM25 Search (Sparse Retrieval)
# ─────────────────────────────────────────────
def bm25_search(query: str, bm25_index, chunks: list[dict], top_k: int = None) -> list[dict]:
    """
    Retrieve top-K chunks using BM25 keyword matching.
    Returns list of chunks with BM25 scores attached.
    """
    top_k = top_k or config.BM25_TOP_K
    tokenized_query = tokenize_for_bm25(query)
    scores = bm25_index.get_scores(tokenized_query)

    # Get top-K indices
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        if scores[idx] > 0:
            chunk = chunks[idx].copy()
            chunk["bm25_score"] = float(scores[idx])
            chunk["retrieval_method"] = "bm25"
            results.append(chunk)

    return results


# ─────────────────────────────────────────────
# Vector Search (Dense ANN Retrieval)
# ─────────────────────────────────────────────
def vector_search(query: str, faiss_index, chunks: list[dict], top_k: int = None) -> list[dict]:
    """
    Retrieve top-K chunks using FAISS HNSW vector search.
    Returns list of chunks with cosine similarity scores attached.
    """
    top_k = top_k or config.VECTOR_TOP_K

    # Embed query
    model = get_embedding_model()
    query_embedding = model.encode([query], normalize_embeddings=True)
    query_embedding = np.array(query_embedding, dtype=np.float32)

    # FAISS search
    distances, indices = faiss_index.search(query_embedding, top_k)

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx >= 0 and idx < len(chunks):
            chunk = chunks[idx].copy()
            # HNSW returns L2 distances; convert to similarity-like score
            # For normalized vectors, L2^2 = 2 - 2*cosine_sim
            cosine_sim = 1.0 - (dist / 2.0)
            chunk["vector_score"] = float(cosine_sim)
            chunk["retrieval_method"] = "vector"
            results.append(chunk)

    return results


# ─────────────────────────────────────────────
# Reciprocal Rank Fusion (RRF)
# ─────────────────────────────────────────────
def reciprocal_rank_fusion(
    bm25_results: list[dict],
    vector_results: list[dict],
    k: int = None,
) -> list[dict]:
    """
    Merge BM25 and vector search results using Reciprocal Rank Fusion.

    RRF(d) = Σ_{m ∈ methods} 1 / (k + rank_m(d))

    This balances precision from BM25 with semantic coverage from vector search.
    """
    k = k or config.RRF_K

    # Build a map: chunk_id -> chunk data + rrf_score
    chunk_map = {}

    # Process BM25 results
    for rank, chunk in enumerate(bm25_results):
        cid = chunk["chunk_id"]
        if cid not in chunk_map:
            chunk_map[cid] = chunk.copy()
            chunk_map[cid]["rrf_score"] = 0.0
            chunk_map[cid]["retrieval_methods"] = []
        chunk_map[cid]["rrf_score"] += 1.0 / (k + rank + 1)
        chunk_map[cid]["bm25_score"] = chunk.get("bm25_score", 0.0)
        if "bm25" not in chunk_map[cid]["retrieval_methods"]:
            chunk_map[cid]["retrieval_methods"].append("bm25")

    # Process vector results
    for rank, chunk in enumerate(vector_results):
        cid = chunk["chunk_id"]
        if cid not in chunk_map:
            chunk_map[cid] = chunk.copy()
            chunk_map[cid]["rrf_score"] = 0.0
            chunk_map[cid]["retrieval_methods"] = []
        chunk_map[cid]["rrf_score"] += 1.0 / (k + rank + 1)
        chunk_map[cid]["vector_score"] = chunk.get("vector_score", 0.0)
        if "vector" not in chunk_map[cid]["retrieval_methods"]:
            chunk_map[cid]["retrieval_methods"].append("vector")

    # Sort by RRF score descending
    fused = sorted(chunk_map.values(), key=lambda x: x["rrf_score"], reverse=True)

    return fused


# ─────────────────────────────────────────────
# Cross-Encoder Reranking
# ─────────────────────────────────────────────
def rerank(query: str, candidates: list[dict], top_n: int = None) -> list[dict]:
    """
    Rerank candidate chunks using a Cross-Encoder model.
    The cross-encoder jointly attends to query + chunk for deeper relevance scoring.
    """
    top_n = top_n or config.RERANK_TOP_N

    if not candidates:
        return []

    reranker = get_reranker_model()

    # Create (query, chunk_text) pairs
    pairs = [(query, chunk["text"]) for chunk in candidates]

    # Get reranker scores
    scores = reranker.predict(pairs)

    # Attach scores and sort
    for chunk, score in zip(candidates, scores):
        chunk["rerank_score"] = float(score)

    # Sort by rerank score descending, take top N
    reranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)[:top_n]

    return reranked


# ─────────────────────────────────────────────
# Full Retrieval Pipeline
# ─────────────────────────────────────────────
def retrieve(
    query: str,
    bm25_index,
    faiss_index,
    chunks: list[dict],
) -> list[dict]:
    """
    Full multi-stage retrieval pipeline:
    1. Parallel BM25 + Vector search
    2. RRF fusion
    3. Cross-Encoder reranking

    Returns top-N reranked chunks.
    """
    # Stage 1: Parallel retrieval
    bm25_results = bm25_search(query, bm25_index, chunks)
    vector_results = vector_search(query, faiss_index, chunks)

    # Stage 2: Reciprocal Rank Fusion
    fused_results = reciprocal_rank_fusion(bm25_results, vector_results)

    # Stage 3: Cross-Encoder reranking (on top candidates from fusion)
    # Take more than final top_n to give reranker a good candidate pool
    rerank_pool = fused_results[: config.RERANK_TOP_N * 5]
    reranked_results = rerank(query, rerank_pool)

    return reranked_results
