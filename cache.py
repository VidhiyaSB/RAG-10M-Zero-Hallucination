"""
Component 9: Caching + Memory Layer
Exact match cache, semantic similarity cache, and session memory.
"""

import time
import hashlib
from collections import OrderedDict
from typing import Optional

import numpy as np

import config


# ─────────────────────────────────────────────
# Exact Match Cache (LRU with TTL)
# ─────────────────────────────────────────────
class ExactCache:
    """LRU cache for exact query string matches with TTL expiration."""

    def __init__(
        self,
        max_size: int = None,
        ttl_seconds: int = None,
    ):
        self.max_size = max_size or config.EXACT_CACHE_MAX_SIZE
        self.ttl = ttl_seconds or config.EXACT_CACHE_TTL_SECONDS
        self._cache: OrderedDict = OrderedDict()
        self._timestamps: dict = {}
        self.hits = 0
        self.misses = 0

    def _make_key(self, query: str) -> str:
        """Normalize query to a cache key."""
        normalized = query.strip().lower()
        return hashlib.md5(normalized.encode()).hexdigest()

    def get(self, query: str) -> Optional[dict]:
        """Look up a cached response for the exact query."""
        key = self._make_key(query)

        if key in self._cache:
            # Check TTL
            if time.time() - self._timestamps[key] > self.ttl:
                # Expired
                del self._cache[key]
                del self._timestamps[key]
                self.misses += 1
                return None

            # Move to end (most recent)
            self._cache.move_to_end(key)
            self.hits += 1
            return self._cache[key]

        self.misses += 1
        return None

    def put(self, query: str, response: dict):
        """Store a response in the cache."""
        key = self._make_key(query)

        if key in self._cache:
            self._cache.move_to_end(key)
        else:
            if len(self._cache) >= self.max_size:
                # Evict oldest
                oldest_key = next(iter(self._cache))
                del self._cache[oldest_key]
                del self._timestamps[oldest_key]

        self._cache[key] = response
        self._timestamps[key] = time.time()

    def clear(self):
        """Clear all cached entries."""
        self._cache.clear()
        self._timestamps.clear()
        self.hits = 0
        self.misses = 0

    def stats(self) -> dict:
        """Return cache statistics."""
        total = self.hits + self.misses
        return {
            "type": "exact",
            "size": len(self._cache),
            "max_size": self.max_size,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total > 0 else 0.0,
        }


# ─────────────────────────────────────────────
# Semantic Cache
# ─────────────────────────────────────────────
class SemanticCache:
    """
    Cache that matches semantically similar queries.
    Uses embedding cosine similarity to find cached responses
    for queries that are close in meaning.
    """

    def __init__(
        self,
        max_size: int = None,
        similarity_threshold: float = None,
    ):
        self.max_size = max_size or config.SEMANTIC_CACHE_MAX_SIZE
        self.threshold = similarity_threshold or config.SEMANTIC_CACHE_SIMILARITY_THRESHOLD
        self._embeddings: list[np.ndarray] = []
        self._queries: list[str] = []
        self._responses: list[dict] = []
        self._embed_model = None
        self.hits = 0
        self.misses = 0

    def _get_model(self):
        """Lazy load embedding model."""
        if self._embed_model is None:
            from indexer import get_embedding_model
            self._embed_model = get_embedding_model()
        return self._embed_model

    def _embed(self, text: str) -> np.ndarray:
        """Embed a query string."""
        model = self._get_model()
        emb = model.encode([text], normalize_embeddings=True)
        return np.array(emb[0], dtype=np.float32)

    def get(self, query: str) -> Optional[dict]:
        """Find a cached response for a semantically similar query."""
        if not self._embeddings:
            self.misses += 1
            return None

        query_emb = self._embed(query)

        # Compute cosine similarities against all cached query embeddings
        cache_matrix = np.array(self._embeddings)
        similarities = np.dot(cache_matrix, query_emb)

        best_idx = int(np.argmax(similarities))
        best_sim = float(similarities[best_idx])

        # Use instance threshold (set at init); avoid importlib.reload which
        # crashes during Streamlit hot-reload ("module config not in sys.modules")
        threshold = self.threshold

        if best_sim >= threshold:
            self.hits += 1
            cached = self._responses[best_idx].copy()
            cached["_cache_info"] = {
                "type": "semantic",
                "original_query": self._queries[best_idx],
                "similarity": round(best_sim, 4),
            }
            return cached

        self.misses += 1
        return None

    def put(self, query: str, response: dict):
        """Store a query-response pair in the semantic cache."""
        if len(self._embeddings) >= self.max_size:
            # Evict oldest
            self._embeddings.pop(0)
            self._queries.pop(0)
            self._responses.pop(0)

        emb = self._embed(query)
        self._embeddings.append(emb)
        self._queries.append(query)
        self._responses.append(response)

    def clear(self):
        """Clear the semantic cache."""
        self._embeddings.clear()
        self._queries.clear()
        self._responses.clear()
        self.hits = 0
        self.misses = 0

    def stats(self) -> dict:
        """Return cache statistics."""
        total = self.hits + self.misses
        return {
            "type": "semantic",
            "size": len(self._embeddings),
            "max_size": self.max_size,
            "threshold": self.threshold,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total > 0 else 0.0,
        }


# ─────────────────────────────────────────────
# Session Memory
# ─────────────────────────────────────────────
class SessionMemory:
    """
    Per-session conversation memory.
    Stores query-response history for context continuity.
    """

    def __init__(self, max_history: int = 20):
        self.max_history = max_history
        self._history: list[dict] = []

    def add(self, query: str, response: dict):
        """Add a query-response pair to session history."""
        self._history.append({
            "query": query,
            "answer": response.get("answer"),
            "timestamp": time.time(),
        })
        # Trim old entries
        if len(self._history) > self.max_history:
            self._history = self._history[-self.max_history:]

    def get_history(self) -> list[dict]:
        """Return full conversation history."""
        return self._history.copy()

    def get_recent(self, n: int = 5) -> list[dict]:
        """Return last N exchanges."""
        return self._history[-n:]

    def clear(self):
        """Clear session memory."""
        self._history.clear()


# ─────────────────────────────────────────────
# Unified Cache Manager
# ─────────────────────────────────────────────
class CacheManager:
    """
    Manages both exact and semantic caches with a unified interface.
    Lookup order: exact cache → semantic cache → miss.
    """

    def __init__(self):
        self.exact = ExactCache()
        self.semantic = SemanticCache()
        self.session = SessionMemory()

    def get(self, query: str) -> Optional[dict]:
        """Try exact cache first, then semantic cache."""
        # Try exact match
        result = self.exact.get(query)
        if result is not None:
            result["_cache_hit"] = "exact"
            return result

        # Try semantic match
        result = self.semantic.get(query)
        if result is not None:
            result["_cache_hit"] = "semantic"
            return result

        return None

    def put(self, query: str, response: dict):
        """Store in both caches."""
        self.exact.put(query, response)
        self.semantic.put(query, response)

    def record_interaction(self, query: str, response: dict):
        """Record in session memory."""
        self.session.add(query, response)

    def clear_all(self):
        """Clear all caches."""
        self.exact.clear()
        self.semantic.clear()
        self.session.clear()

    def stats(self) -> dict:
        """Return combined cache statistics."""
        return {
            "exact_cache": self.exact.stats(),
            "semantic_cache": self.semantic.stats(),
            "session_history_length": len(self.session._history),
        }
