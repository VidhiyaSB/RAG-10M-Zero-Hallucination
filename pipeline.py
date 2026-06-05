"""
RAG Pipeline Orchestrator
Wires all 10 components together into a unified query pipeline.
"""

import json
import time

import config
from ingest import run_ingestion_pipeline
from indexer import (
    build_bm25_index,
    build_faiss_index,
    save_indices,
    load_indices,
    indices_exist,
)
from retriever import retrieve, bm25_search, vector_search, reciprocal_rank_fusion, rerank
from confidence import score_all_chunks, filter_low_confidence
from generator import generate_response, validate_citations
from hallucination_guard import validate_response
from cache import CacheManager
from observability import PipelineTracer, traced_span


class RAGPipeline:
    """
    Main RAG Pipeline orchestrating all 10 components:
    1. Ingestion + Normalization
    2. Hybrid Retrieval (BM25 + Vector)
    3. ANN + Reranking
    4. Source Confidence Scoring
    5. Constrained Generation
    6. Citation-Backed Responses
    7. Hallucination Fallback
    8. Continuous Evals (via evaluator.py)
    9. Caching + Memory
    10. Observability
    """

    def __init__(self):
        self.bm25_index = None
        self.faiss_index = None
        self.embeddings = None
        self.chunks = None
        self.documents = None
        self.cache = CacheManager()
        self.is_ready = False

    def initialize(self, force_reingest: bool = False):
        """
        Initialize the pipeline: ingest docs if needed, build/load indices.
        """
        print("=" * 60)
        print("INITIALIZING RAG PIPELINE")
        print("=" * 60)

        if not force_reingest and indices_exist():
            print("Found existing indices. Loading...")
            self.bm25_index, self.faiss_index, self.embeddings, self.chunks = load_indices()
            # Load documents too
            docs_path = config.DATA_DIR / "documents.json"
            if docs_path.exists():
                with open(docs_path, "r", encoding="utf-8") as f:
                    self.documents = json.load(f)
        else:
            # Full ingestion + indexing
            self.documents, self.chunks = run_ingestion_pipeline()
            self.bm25_index, self.faiss_index, self.embeddings = self._build_indices(self.chunks)

        self.is_ready = True
        print(f"\nPipeline ready: {len(self.chunks)} chunks indexed.")
        print("=" * 60)

    def _build_indices(self, chunks):
        """Build BM25 and FAISS indices from chunks."""
        bm25 = build_bm25_index(chunks)
        faiss_index, embeddings = build_faiss_index(chunks)
        save_indices(bm25, faiss_index, embeddings, chunks)
        return bm25, faiss_index, embeddings

    def query(
        self,
        query: str,
        confidence_threshold: float = None,
        enable_cache: bool = True,
    ) -> dict:
        """
        Execute the full RAG query pipeline:

        Cache Check → Hybrid Retrieval → RRF Fusion → Rerank →
        Confidence Scoring → Constrained Generation → NLI Validation →
        Citation Verification → Cache Store → Return

        Returns a structured response dict.
        """
        if not self.is_ready:
            return {"error": "Pipeline not initialized. Call .initialize() first."}

        # ─── Input Sanitization ───
        query = (query or "").strip()
        if not query:
            return {"error": "Empty query."}
        if len(query) > 2000:
            query = query[:2000]  # hard cap to prevent abuse

        tracer = PipelineTracer()
        tracer.set_query(query)

        try:
            # ─── Step 0: Cache Check ───
            if enable_cache:
                with traced_span(tracer, "cache_lookup") as span:
                    span.input_summary = f"Query: {query[:80]}"
                    cached = self.cache.get(query)
                    if cached is not None:
                        span.output_summary = f"Cache HIT ({cached.get('_cache_hit', 'unknown')})"
                        span.metadata = {"cache_hit": True, "type": cached.get("_cache_hit")}
                        tracer.finish("cache_hit")
                        tracer.save_to_file()
                        cached["trace"] = tracer.to_dict()
                        return cached
                    span.output_summary = "Cache MISS"
                    span.metadata = {"cache_hit": False}

            # ─── Step 1: BM25 Search ───
            with traced_span(tracer, "bm25_search") as span:
                span.input_summary = f"Query: {query[:80]}"
                bm25_results = bm25_search(query, self.bm25_index, self.chunks)
                span.output_summary = f"{len(bm25_results)} results"
                span.metadata = {"num_results": len(bm25_results)}

            # ─── Step 2: Vector Search ───
            with traced_span(tracer, "vector_search") as span:
                span.input_summary = f"Query: {query[:80]}"
                vector_results = vector_search(query, self.faiss_index, self.chunks)
                span.output_summary = f"{len(vector_results)} results"
                span.metadata = {"num_results": len(vector_results)}

            # ─── Step 3: RRF Fusion ───
            with traced_span(tracer, "rrf_fusion") as span:
                span.input_summary = f"BM25: {len(bm25_results)}, Vector: {len(vector_results)}"
                fused = reciprocal_rank_fusion(bm25_results, vector_results)
                span.output_summary = f"{len(fused)} fused results"
                span.metadata = {
                    "num_fused": len(fused),
                    "top_rrf_score": fused[0]["rrf_score"] if fused else None,
                }

            # ─── Step 4: Cross-Encoder Reranking ───
            with traced_span(tracer, "rerank") as span:
                rerank_pool = fused[:config.RERANK_TOP_N * 5]
                span.input_summary = f"{len(rerank_pool)} candidates"
                reranked = rerank(query, rerank_pool)
                span.output_summary = f"Top {len(reranked)} after reranking"
                span.metadata = {
                    "num_reranked": len(reranked),
                    "top_rerank_score": reranked[0].get("rerank_score") if reranked else None,
                }

            # ─── Step 5: Confidence Scoring ───
            with traced_span(tracer, "confidence_scoring") as span:
                span.input_summary = f"{len(reranked)} chunks"
                scored = score_all_chunks(reranked)
                filtered, confidence_passed = filter_low_confidence(
                    scored, confidence_threshold or config.CONFIDENCE_THRESHOLD
                )
                span.output_summary = (
                    f"{len(filtered)} chunks passed threshold "
                    f"(threshold={confidence_threshold or config.CONFIDENCE_THRESHOLD})"
                )
                span.metadata = {
                    "num_passed": len(filtered),
                    "confidence_passed": confidence_passed,
                    "scores": [
                        {"chunk_id": c["chunk_id"], "score": c["confidence_score"]}
                        for c in scored[:5]
                    ],
                }

            # ─── Step 6: Constrained Generation ───
            with traced_span(tracer, "generation") as span:
                context_for_gen = filtered if confidence_passed else scored[:3]
                span.input_summary = f"{len(context_for_gen)} context chunks"

                if confidence_passed:
                    response = generate_response(query, context_for_gen)
                    response = validate_citations(response, context_for_gen)
                else:
                    response = {
                        "answer": None,
                        "citations": [],
                        "confidence": "insufficient",
                    }

                span.output_summary = f"Confidence: {response.get('confidence')}"
                span.metadata = {
                    "model": response.get("model"),
                    "tokens": response.get("tokens_used"),
                    "num_citations": len(response.get("citations", [])),
                }

            # ─── Step 7: NLI Validation ───
            with traced_span(tracer, "nli_validation") as span:
                span.input_summary = f"Validating answer (confidence_passed={confidence_passed})"
                validation = validate_response(
                    query, context_for_gen, response, confidence_passed
                )
                span.output_summary = f"Validated: {validation['validated']}"
                span.metadata = {
                    "validated": validation["validated"],
                    "reason": validation["reason"],
                    "nli_scores": {
                        k: v
                        for k, v in (validation.get("nli_result") or {}).items()
                        if k != "sentence_scores"
                    },
                }

            # ─── Build Final Result ───
            if validation["validated"]:
                final_answer = response.get("answer")
                final_status = "ok"
            else:
                final_answer = validation["fallback_message"]
                final_status = "fallback"

            result = {
                "query": query,
                "answer": final_answer,
                "citations": response.get("citations", []),
                "all_citations_verified": response.get("all_citations_verified"),
                "confidence": response.get("confidence"),
                "validation": {
                    "validated": validation["validated"],
                    "reason": validation["reason"],
                },
                "retrieved_chunks": [
                    {
                        "chunk_id": c.get("chunk_id"),
                        "doc_title": c.get("doc_title"),
                        "text": c.get("text", "")[:300],
                        "confidence_score": c.get("confidence_score"),
                        "rerank_score": c.get("rerank_score"),
                        "source_url": c.get("source_url"),
                    }
                    for c in scored
                ],
                "nli_result": validation.get("nli_result"),
                "tokens_used": response.get("tokens_used"),
            }

            # ─── Cache Store ───
            if enable_cache and validation["validated"]:
                self.cache.put(query, result)
            self.cache.record_interaction(query, result)

            # ─── Finalize Trace ───
            tracer.finish(final_status)
            tracer.save_to_file()
            result["trace"] = tracer.to_dict()

            return result

        except Exception as e:
            tracer.finish("error")
            tracer.save_to_file()
            return {
                "query": query,
                "answer": None,
                "error": str(e),
                "trace": tracer.to_dict(),
            }

    def get_cache_stats(self) -> dict:
        """Return cache statistics."""
        return self.cache.stats()

    def clear_cache(self):
        """Clear all caches."""
        self.cache.clear_all()

    def get_corpus_stats(self) -> dict:
        """Return corpus statistics."""
        if not self.is_ready:
            return {"status": "not_initialized"}

        return {
            "num_documents": len(self.documents) if self.documents else 0,
            "num_chunks": len(self.chunks) if self.chunks else 0,
            "index_size_vectors": self.faiss_index.ntotal if self.faiss_index else 0,
        }


# ─────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    pipeline = RAGPipeline()
    pipeline.initialize()

    print("\n" + "=" * 60)
    print("RAG Pipeline Ready! Enter queries (type 'quit' to exit):")
    print("=" * 60)

    while True:
        query = input("\n> Query: ").strip()
        if query.lower() in ("quit", "exit", "q"):
            break
        if not query:
            continue

        result = pipeline.query(query)

        print(f"\n{'─' * 50}")
        print(f"Answer: {result.get('answer', 'N/A')}")
        print(f"Confidence: {result.get('confidence', 'N/A')}")
        print(f"Validated: {result.get('validation', {}).get('validated', 'N/A')}")

        citations = result.get("citations", [])
        if citations:
            print(f"\nCitations ({len(citations)}):")
            for i, c in enumerate(citations):
                print(f"  [{i+1}] {c.get('source', '?')}: \"{c.get('claim', '')}\"")

        trace = result.get("trace", {})
        if trace:
            total_ms = trace.get("total_duration_ms", 0)
            print(f"\nLatency: {total_ms:.0f}ms")
