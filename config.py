"""
RAG Pipeline Configuration
Central configuration for all pipeline components.
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file (override existing to prevent caching stale keys)
load_dotenv(override=True)

# ─────────────────────────────────────────────
# LLM Configuration (Mistral)
# ─────────────────────────────────────────────
MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY", "")
if not MISTRAL_API_KEY:
    import warnings
    warnings.warn(
        "MISTRAL_API_KEY not found in environment. "
        "Generation will fail. Add it to your .env file.",
        stacklevel=2,
    )
MISTRAL_MODEL = "mistral-large-latest"
MISTRAL_TEMPERATURE = 0.0  # Greedy decoding for deterministic output
MISTRAL_MAX_TOKENS = 2048

# ─────────────────────────────────────────────
# Embedding Model
# ─────────────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# ─────────────────────────────────────────────
# Reranker Model (Cross-Encoder)
# ─────────────────────────────────────────────
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# ─────────────────────────────────────────────
# NLI Model (Hallucination Detection)
# ─────────────────────────────────────────────
NLI_MODEL = "cross-encoder/nli-deberta-v3-base"

# ─────────────────────────────────────────────
# Chunking
# ─────────────────────────────────────────────
CHUNK_SIZE = 512          # tokens per chunk
CHUNK_OVERLAP = 50        # token overlap between chunks
MIN_CHUNK_LENGTH = 50     # minimum characters for a valid chunk

# ─────────────────────────────────────────────
# Retrieval
# ─────────────────────────────────────────────
BM25_TOP_K = 50           # top-K from BM25
VECTOR_TOP_K = 50         # top-K from FAISS ANN
RRF_K = 60                # RRF fusion constant
RERANK_TOP_N = 10         # final top-N after reranking

# ─────────────────────────────────────────────
# Source Confidence Scoring Weights
# ─────────────────────────────────────────────
CONFIDENCE_WEIGHTS = {
    "relevance": 0.40,     # w1: reranker score
    "freshness": 0.15,     # w2: recency decay
    "trust": 0.20,         # w3: source authority
    "agreement": 0.25,     # w4: cross-chunk overlap
}
CONFIDENCE_THRESHOLD = 0.45  # minimum overall confidence to proceed with generation
FRESHNESS_DECAY_LAMBDA = 0.001  # decay constant for timestamp-based freshness

# Trust tiers for known sources
SOURCE_TRUST_TIERS = {
    "wikipedia.org": 0.85,
    "arxiv.org": 0.90,
    "gov": 0.95,
    "default": 0.50,
}

# ─────────────────────────────────────────────
# NLI / Hallucination Validation
# ─────────────────────────────────────────────
NLI_ENTAILMENT_THRESHOLD = 0.60  # minimum entailment probability to pass
NLI_CONTRADICTION_THRESHOLD = 0.30  # if contradiction prob > this, fail

# ─────────────────────────────────────────────
# Caching
# ─────────────────────────────────────────────
EXACT_CACHE_MAX_SIZE = 500
EXACT_CACHE_TTL_SECONDS = 86400  # 24 hours
SEMANTIC_CACHE_SIMILARITY_THRESHOLD = 0.85
SEMANTIC_CACHE_MAX_SIZE = 200

# ─────────────────────────────────────────────
# Deduplication
# ─────────────────────────────────────────────
MINHASH_NUM_PERM = 128
MINHASH_SIMILARITY_THRESHOLD = 0.8

# ─────────────────────────────────────────────
# Wikipedia Ingestion
# ─────────────────────────────────────────────
WIKIPEDIA_TOPICS = [
    "Albert Einstein", "Quantum computing", "Machine learning",
    "Solar System", "Photosynthesis", "World War II",
    "DNA", "Artificial intelligence", "Climate change",
    "Python (programming language)", "Internet", "Moon landing",
    "Theory of relativity", "Blockchain", "Renaissance",
    "Human brain", "Mars", "Electric vehicle",
    "Antibiotics", "Deep learning", "Black hole",
    "Olympic Games", "RNA", "Protein folding",
    "CRISPR gene editing", "Space exploration", "Plate tectonics",
    "Hubble Space Telescope", "Cryptography", "Natural language processing",
    "Semiconductor", "Nuclear fusion", "Vaccine",
    "Coral reef", "Gravitational wave", "Microprocessor",
    "Charles Darwin", "Neuroscience", "Supernova",
    "Nanotechnology", "Continental drift", "Algorithm",
    "Genome", "Exoplanet", "Water cycle",
    "Transistor", "Periodic table", "Evolution",
    "General relativity", "Higgs boson",
]

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
import pathlib

PROJECT_DIR = pathlib.Path(__file__).parent
DATA_DIR = PROJECT_DIR / "data"
INDEX_DIR = PROJECT_DIR / "indices"
LOG_DIR = PROJECT_DIR / "logs"

# Ensure directories exist
DATA_DIR.mkdir(exist_ok=True)
INDEX_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────────
# Observability
# ─────────────────────────────────────────────
ENABLE_TRACING = True
LOG_FILE = LOG_DIR / "pipeline_traces.jsonl"

# ─────────────────────────────────────────────
# Fallback Messages
# ─────────────────────────────────────────────
FALLBACK_MESSAGE = "Insufficient evidence found. Unable to provide a reliable answer based on the available documents."
