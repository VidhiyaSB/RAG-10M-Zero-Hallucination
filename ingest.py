"""
Component 1: Ingestion + Normalization Engine
Handles document fetching, cleaning, deduplication, and semantic chunking.
"""

import re
import json
import hashlib
import time
from datetime import datetime, timezone
from typing import Optional

import requests
from bs4 import BeautifulSoup
from datasketch import MinHash, MinHashLSH

import config


# ─────────────────────────────────────────────
# Document Schema
# ─────────────────────────────────────────────
def create_document(
    doc_id: str,
    title: str,
    raw_text: str,
    clean_text: str,
    source_url: str,
    source_domain: str = "wikipedia.org",
    metadata: Optional[dict] = None,
) -> dict:
    """Create a standardized document record."""
    return {
        "doc_id": doc_id,
        "title": title,
        "raw_text": raw_text,
        "clean_text": clean_text,
        "source_url": source_url,
        "source_domain": source_domain,
        "ingested_at": datetime.now(timezone.utc).isoformat(),
        "word_count": len(clean_text.split()),
        "char_count": len(clean_text),
        "version": 1,
        "metadata": metadata or {},
    }


def create_chunk(
    chunk_id: str,
    doc_id: str,
    doc_title: str,
    text: str,
    chunk_index: int,
    total_chunks: int,
    source_url: str,
    source_domain: str,
    doc_timestamp: str,
) -> dict:
    """Create a standardized chunk record."""
    return {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "doc_title": doc_title,
        "text": text,
        "chunk_index": chunk_index,
        "total_chunks": total_chunks,
        "source_url": source_url,
        "source_domain": source_domain,
        "doc_timestamp": doc_timestamp,
        "char_count": len(text),
        "word_count": len(text.split()),
    }


# ─────────────────────────────────────────────
# Wikipedia Fetcher
# ─────────────────────────────────────────────
# Wikipedia API requires a descriptive User-Agent header per their policy
_WIKI_SESSION = None


def _get_wiki_session() -> requests.Session:
    """Get a reusable requests session with proper headers for Wikipedia API."""
    global _WIKI_SESSION
    if _WIKI_SESSION is None:
        _WIKI_SESSION = requests.Session()
        _WIKI_SESSION.headers.update({
            "User-Agent": "RAGPipelineDemo/1.0 (educational project; contact: demo@example.com)",
            "Accept": "application/json",
        })
    return _WIKI_SESSION


def fetch_wikipedia_article(title: str) -> Optional[dict]:
    """Fetch a single Wikipedia article via the MediaWiki API."""
    api_url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "titles": title,
        "prop": "extracts|info",
        "explaintext": True,
        "format": "json",
        "inprop": "url",
    }

    try:
        session = _get_wiki_session()
        resp = session.get(api_url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        pages = data.get("query", {}).get("pages", {})
        for page_id, page in pages.items():
            if page_id == "-1":
                print(f"  [SKIP] Article not found: {title}")
                return None

            raw_text = page.get("extract", "")
            if not raw_text or len(raw_text) < 200:
                print(f"  [SKIP] Article too short: {title}")
                return None

            clean_text = normalize_text(raw_text)
            source_url = page.get("fullurl", f"https://en.wikipedia.org/wiki/{title}")

            doc_id = hashlib.md5(f"wiki_{title}".encode()).hexdigest()[:12]

            return create_document(
                doc_id=doc_id,
                title=page.get("title", title),
                raw_text=raw_text,
                clean_text=clean_text,
                source_url=source_url,
                source_domain="wikipedia.org",
                metadata={
                    "page_id": page_id,
                    "source": "wikipedia",
                },
            )
    except Exception as e:
        print(f"  [ERROR] Failed to fetch '{title}': {e}")
        return None

    return None


def fetch_all_wikipedia_articles(topics: list[str] = None) -> list[dict]:
    """Fetch all configured Wikipedia articles."""
    topics = topics or config.WIKIPEDIA_TOPICS
    documents = []

    print(f"Fetching {len(topics)} Wikipedia articles...")
    for i, topic in enumerate(topics):
        print(f"  [{i+1}/{len(topics)}] Fetching: {topic}")
        doc = fetch_wikipedia_article(topic)
        if doc:
            documents.append(doc)
        time.sleep(1.0)  # polite rate limiting (Wikipedia requires >0.5s between requests)

    print(f"Successfully fetched {len(documents)} / {len(topics)} articles.")
    return documents


# ─────────────────────────────────────────────
# Text Normalization
# ─────────────────────────────────────────────
def normalize_text(text: str) -> str:
    """Clean and standardize raw text."""
    # Remove excessive whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    # Remove Wikipedia section markers like == Heading ==
    text = re.sub(r"={2,}\s*", "", text)
    # Strip leading/trailing whitespace per line
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)
    # Remove empty lines at start/end
    text = text.strip()
    return text


# ─────────────────────────────────────────────
# Deduplication (MinHash LSH)
# ─────────────────────────────────────────────
def compute_minhash(text: str, num_perm: int = None) -> MinHash:
    """Compute MinHash signature for a text document."""
    num_perm = num_perm or config.MINHASH_NUM_PERM
    m = MinHash(num_perm=num_perm)
    # Use word-level 3-grams (shingles)
    words = text.lower().split()
    for i in range(len(words) - 2):
        shingle = " ".join(words[i : i + 3])
        m.update(shingle.encode("utf-8"))
    return m


def deduplicate_documents(documents: list[dict]) -> list[dict]:
    """Remove near-duplicate documents using MinHash LSH."""
    if not documents:
        return documents

    lsh = MinHashLSH(
        threshold=config.MINHASH_SIMILARITY_THRESHOLD,
        num_perm=config.MINHASH_NUM_PERM,
    )

    unique_docs = []
    seen_ids = set()

    for doc in documents:
        mh = compute_minhash(doc["clean_text"])

        # Check for near-duplicates
        result = lsh.query(mh)
        if result:
            print(f"  [DEDUP] Skipping duplicate: {doc['title']} (similar to {result[0]})")
            continue

        try:
            lsh.insert(doc["doc_id"], mh)
            unique_docs.append(doc)
            seen_ids.add(doc["doc_id"])
        except ValueError:
            # Already inserted (exact same doc_id)
            pass

    removed = len(documents) - len(unique_docs)
    if removed > 0:
        print(f"  [DEDUP] Removed {removed} duplicate documents.")
    else:
        print(f"  [DEDUP] No duplicates found.")

    return unique_docs


# ─────────────────────────────────────────────
# Semantic Chunking
# ─────────────────────────────────────────────
def chunk_document(document: dict) -> list[dict]:
    """Split a document into overlapping chunks using word-level sliding window."""
    text = document["clean_text"]
    words = text.split()

    if len(words) < config.MIN_CHUNK_LENGTH // 5:
        # Document too short, make it a single chunk
        chunk_id = f"{document['doc_id']}_c0"
        return [
            create_chunk(
                chunk_id=chunk_id,
                doc_id=document["doc_id"],
                doc_title=document["title"],
                text=text,
                chunk_index=0,
                total_chunks=1,
                source_url=document["source_url"],
                source_domain=document["source_domain"],
                doc_timestamp=document["ingested_at"],
            )
        ]

    chunks = []
    chunk_size = config.CHUNK_SIZE
    overlap = config.CHUNK_OVERLAP
    step = chunk_size - overlap

    start = 0
    chunk_index = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_text = " ".join(words[start:end])

        if len(chunk_text) >= config.MIN_CHUNK_LENGTH:
            chunk_id = f"{document['doc_id']}_c{chunk_index}"
            chunks.append(
                create_chunk(
                    chunk_id=chunk_id,
                    doc_id=document["doc_id"],
                    doc_title=document["title"],
                    text=chunk_text,
                    chunk_index=chunk_index,
                    total_chunks=-1,  # will be updated after
                    source_url=document["source_url"],
                    source_domain=document["source_domain"],
                    doc_timestamp=document["ingested_at"],
                )
            )
            chunk_index += 1

        start += step

    # Update total_chunks count
    for c in chunks:
        c["total_chunks"] = len(chunks)

    return chunks


def chunk_all_documents(documents: list[dict]) -> list[dict]:
    """Chunk all documents and return flat list of all chunks."""
    all_chunks = []

    for doc in documents:
        doc_chunks = chunk_document(doc)
        all_chunks.extend(doc_chunks)

    print(f"Chunked {len(documents)} documents into {len(all_chunks)} chunks.")
    return all_chunks


# ─────────────────────────────────────────────
# Full Ingestion Pipeline
# ─────────────────────────────────────────────
def run_ingestion_pipeline(topics: list[str] = None) -> tuple[list[dict], list[dict]]:
    """
    Run the complete ingestion pipeline:
    1. Fetch documents from Wikipedia
    2. Normalize text
    3. Deduplicate
    4. Chunk into indexed segments

    Returns (documents, chunks)
    """
    print("=" * 60)
    print("STAGE 1: INGESTION + NORMALIZATION")
    print("=" * 60)

    # Step 1: Fetch
    documents = fetch_all_wikipedia_articles(topics)

    # Step 2: Deduplicate
    print("\nRunning deduplication...")
    documents = deduplicate_documents(documents)

    # Step 3: Chunk
    print("\nChunking documents...")
    chunks = chunk_all_documents(documents)

    # Step 4: Save raw data
    docs_path = config.DATA_DIR / "documents.json"
    chunks_path = config.DATA_DIR / "chunks.json"

    with open(docs_path, "w", encoding="utf-8") as f:
        json.dump(documents, f, indent=2, ensure_ascii=False)

    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(documents)} documents to {docs_path}")
    print(f"Saved {len(chunks)} chunks to {chunks_path}")
    print("=" * 60)

    return documents, chunks


if __name__ == "__main__":
    docs, chunks = run_ingestion_pipeline()
    print(f"\nDone! {len(docs)} docs → {len(chunks)} chunks")
