"""
Component 4: Source Confidence Scoring
Scores each retrieved chunk based on relevance, freshness, trust, and agreement.
"""

import math
import numpy as np
from datetime import datetime, timezone

import config
from indexer import get_embedding_model


# ─────────────────────────────────────────────
# Individual Score Components
# ─────────────────────────────────────────────
def compute_relevance_score(chunk: dict) -> float:
    """
    Relevance score derived from the reranker.
    Normalize raw rerank score to [0, 1] using sigmoid.
    """
    raw_score = chunk.get("rerank_score", 0.0)
    # Cross-encoder scores typically range from -10 to 10
    # Sigmoid normalization: σ(x) = 1 / (1 + e^(-x))
    normalized = 1.0 / (1.0 + math.exp(-raw_score))
    return normalized


def compute_freshness_score(chunk: dict) -> float:
    """
    Freshness score based on exponential decay from document timestamp.
    More recent documents get higher scores.
    S_freshness = e^(-λ * days_old)
    """
    try:
        doc_time = datetime.fromisoformat(chunk.get("doc_timestamp", ""))
        if doc_time.tzinfo is None:
            doc_time = doc_time.replace(tzinfo=timezone.utc)
        now = datetime.now(timezone.utc)
        days_old = (now - doc_time).total_seconds() / 86400.0
        score = math.exp(-config.FRESHNESS_DECAY_LAMBDA * days_old)
        return max(0.0, min(1.0, score))
    except (ValueError, TypeError):
        return 0.5  # default if timestamp is missing or invalid


def compute_trust_score(chunk: dict) -> float:
    """
    Trust score based on source domain authority tier.
    """
    domain = chunk.get("source_domain", "unknown")

    # Check against known trust tiers
    for tier_key, tier_score in config.SOURCE_TRUST_TIERS.items():
        if tier_key in domain:
            return tier_score

    return config.SOURCE_TRUST_TIERS.get("default", 0.50)


def compute_agreement_score(chunk: dict, all_chunks: list[dict]) -> float:
    """
    Agreement/overlap score: how well this chunk's content is corroborated
    by other independently retrieved chunks.
    Uses word overlap (Jaccard similarity) as a fast proxy.
    """
    if len(all_chunks) <= 1:
        return 0.5  # neutral if only one chunk

    chunk_words = set(chunk["text"].lower().split())
    if not chunk_words:
        return 0.0

    similarities = []
    for other in all_chunks:
        if other["chunk_id"] == chunk["chunk_id"]:
            continue
        # Skip chunks from the same document section (adjacent chunks naturally overlap)
        if other["doc_id"] == chunk["doc_id"]:
            continue

        other_words = set(other["text"].lower().split())
        if not other_words:
            continue

        # Jaccard similarity
        intersection = len(chunk_words & other_words)
        union = len(chunk_words | other_words)
        jaccard = intersection / union if union > 0 else 0.0
        similarities.append(jaccard)

    if not similarities:
        return 0.3  # no cross-document agreement data

    # Average similarity across other chunks (boosted)
    avg_sim = sum(similarities) / len(similarities)
    # Scale up since Jaccard on text is typically low
    return min(1.0, avg_sim * 5.0)


# ─────────────────────────────────────────────
# Combined Confidence Score
# ─────────────────────────────────────────────
def score_chunk(chunk: dict, all_chunks: list[dict]) -> dict:
    """
    Compute the weighted confidence score for a single chunk.

    Confidence = w1 * S_relevance + w2 * S_freshness + w3 * S_trust + w4 * S_agreement
    """
    weights = config.CONFIDENCE_WEIGHTS

    s_relevance = compute_relevance_score(chunk)
    s_freshness = compute_freshness_score(chunk)
    s_trust = compute_trust_score(chunk)
    s_agreement = compute_agreement_score(chunk, all_chunks)

    confidence = (
        weights["relevance"] * s_relevance
        + weights["freshness"] * s_freshness
        + weights["trust"] * s_trust
        + weights["agreement"] * s_agreement
    )

    # Attach detailed scores to chunk
    chunk["confidence_score"] = round(confidence, 4)
    chunk["confidence_breakdown"] = {
        "relevance": round(s_relevance, 4),
        "freshness": round(s_freshness, 4),
        "trust": round(s_trust, 4),
        "agreement": round(s_agreement, 4),
        "weights": weights,
    }

    return chunk


def score_all_chunks(chunks: list[dict]) -> list[dict]:
    """Score all retrieved chunks and sort by confidence."""
    scored = [score_chunk(c, chunks) for c in chunks]
    scored.sort(key=lambda x: x["confidence_score"], reverse=True)
    return scored


# ─────────────────────────────────────────────
# Confidence Filter
# ─────────────────────────────────────────────
def filter_low_confidence(
    scored_chunks: list[dict],
    threshold: float = None,
) -> tuple[list[dict], bool]:
    """
    Filter out chunks below the confidence threshold.
    Returns (filtered_chunks, sufficient_evidence).
    If no chunks pass the threshold, returns ([], False).
    """
    threshold = threshold or config.CONFIDENCE_THRESHOLD

    filtered = [c for c in scored_chunks if c.get("confidence_score", 0) >= threshold]

    sufficient = len(filtered) > 0

    if not sufficient:
        print(f"  [CONFIDENCE] No chunks met threshold ({threshold}). "
              f"Best score: {scored_chunks[0]['confidence_score'] if scored_chunks else 'N/A'}")

    return filtered, sufficient
