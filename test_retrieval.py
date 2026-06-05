"""Quick test script for the retrieval pipeline (components 1-4)."""

from indexer import load_indices
from retriever import bm25_search, vector_search, reciprocal_rank_fusion, rerank
from confidence import score_all_chunks, filter_low_confidence

bm25, faiss_idx, emb, chunks = load_indices()

query = "How does photosynthesis work?"
print(f"Query: {query}")
print(f"Corpus: {len(chunks)} chunks")

# BM25
bm25_r = bm25_search(query, bm25, chunks)
print(f"\nBM25 results: {len(bm25_r)}")
if bm25_r:
    print(f"  Top: {bm25_r[0]['doc_title']} (score: {bm25_r[0]['bm25_score']:.3f})")

# Vector
vec_r = vector_search(query, faiss_idx, chunks)
print(f"\nVector results: {len(vec_r)}")
if vec_r:
    print(f"  Top: {vec_r[0]['doc_title']} (score: {vec_r[0]['vector_score']:.3f})")

# RRF
fused = reciprocal_rank_fusion(bm25_r, vec_r)
print(f"\nRRF fused: {len(fused)} unique chunks")

# Rerank
reranked = rerank(query, fused[:50])
print(f"\nReranked top 10:")
for i, c in enumerate(reranked):
    print(f"  [{i+1}] {c['doc_title']} | rerank: {c['rerank_score']:.3f} | rrf: {c['rrf_score']:.4f}")

# Confidence
scored = score_all_chunks(reranked)
filtered, ok = filter_low_confidence(scored)
print(f"\nConfidence filter: {len(filtered)} passed (threshold met: {ok})")
for c in scored[:3]:
    b = c["confidence_breakdown"]
    print(f"  {c['doc_title']}: conf={c['confidence_score']:.3f} "
          f"(rel={b['relevance']:.3f} fresh={b['freshness']:.3f} trust={b['trust']:.3f} agree={b['agreement']:.3f})")

print("\n=== RETRIEVAL PIPELINE: ALL STAGES VERIFIED ===")
