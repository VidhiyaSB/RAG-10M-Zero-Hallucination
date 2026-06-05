# Zero-Hallucination RAG Architecture: A Deep Dive

Welcome to the **Zero-Hallucination RAG Pipeline**. This repository provides a complete, production-grade implementation of a Retrieval-Augmented Generation (RAG) system designed to scale securely to millions of documents. 

If you are familiar with the basics of RAG (embed document -> store in vector DB -> retrieve -> pass to LLM), you know that "Naive RAG" suffers from a critical flaw: **Hallucination at Scale**. As your document corpus grows, vector similarity alone retrieves irrelevant context, and generative LLMs will confidently synthesize incorrect answers from that noise.

This pipeline solves that problem through a **10-Component Architecture** relying on Hybrid Retrieval, Cross-Encoder Reranking, Source Confidence Scoring, and post-generation Natural Language Inference (NLI) validation.

---

## 🏗️ Architecture Overview

The pipeline strictly adheres to the principle of "Refuse to Answer if Unsure." It processes queries through the following lifecycle:

1. **Check Cache**: Exact or semantic similarity cache hit? Serve immediately.
2. **Hybrid Search**: Query BM25 (Sparse) + FAISS HNSW (Dense) simultaneously.
3. **Fusion**: Combine results using Reciprocal Rank Fusion (RRF).
4. **Rerank**: Score top candidates with a heavy Cross-Encoder model.
5. **Score Confidence**: Grade chunks based on Relevance, Freshness, and Trust. Filter out low-quality context.
6. **Generate**: Force the LLM (Mistral) into a strict JSON schema, demanding exact quote extraction.
7. **Guard**: Run the generated answer through an NLI model (DeBERTa). If the answer contradicts the source chunks, trigger a fallback.

---

## 🧠 Core Concepts Primer: The Complete Breakdown

If you are transitioning into advanced AI architecture, here are the foundational definitions you need to understand this codebase in its entirety.

### 1. Chunks & Chunking (Sliding Window)
Language models have context limits (the maximum number of tokens they can read at once). If you have a 10,000-page manual, you cannot feed it into an LLM all at once, nor can you search through it efficiently. 
- **Chunking** is the process of breaking a massive document down into smaller, bite-sized pieces (e.g., 500 words per chunk).
- **The Problem with Naive Chunking:** If you just cut a document exactly every 500 words, you might slice a critical sentence in half. The first half ends up in Chunk A, and the second half in Chunk B. Neither chunk makes sense on its own.
- **The Solution (Sliding Window):** We use an "overlap." For example, Chunk 2 starts 50 words *before* Chunk 1 ends. This "sliding window" ensures that boundaries overlap, preserving the semantic context of sentences that occur at the seams of chunks.

### 2. Embeddings
An embedding is a translation of human language into a mathematical array of numbers (a high-dimensional vector). Models like `MiniLM` read text and plot it as a coordinate in a high-dimensional space (e.g., a space with 384 dimensions). 
The magic of embeddings is that **concepts that mean the same thing are plotted physically close together.** For example, the vector for "dog" and the vector for "canine" will be clustered tightly together, even though they share no exact letters.

### 3. Sparse vs. Dense Search (Hybrid Retrieval)
- **Dense Search (Vectors):** Uses embeddings to search by *semantic meaning*. If a user searches for "canine diseases", a Dense Search will measure the distance between that query vector and the document vectors. It will successfully retrieve a document about "sick dogs" even if the exact words "canine" or "diseases" aren't in the document. We use **FAISS HNSW** (a highly optimized Facebook library) to search these vectors. However, Dense Search is notoriously bad at exact string matching (like searching for a specific serial number or weird acronym).
- **Sparse Search (Keywords):** Uses classic keyword matching (like Google search in the 2000s). It searches for exact word matches based on Term Frequency-Inverse Document Frequency (TF-IDF). We use the **BM25** algorithm for this. It is fast and finds exact IDs perfectly.
- **Hybrid Search:** By running Dense Search and Sparse Search *simultaneously*, and merging the results, we get the absolute best of both worlds: deep semantic understanding + exact keyword precision.

### 4. Bi-Encoders vs. Cross-Encoders
When ranking which chunks are most relevant to a query:
- **Bi-Encoder:** Encodes the query into a vector, encodes the document into a vector separately, and measures the mathematical distance (Cosine Similarity) between them. This is extremely fast (you can search millions of documents in milliseconds), but it's "dumb". It lacks deep linguistic nuance. We use this for the initial retrieval of thousands of chunks.
- **Cross-Encoder:** Feeds both the query AND the document into a neural network *at the exact same time*. The transformer uses "self-attention" to compare every single word in the query against every single word in the document simultaneously. It understands complex nuances (e.g., it knows that "How to get from New York to London" is fundamentally different from "How to get from London to New York"). It is incredibly computationally expensive and slow, so we only use it to "Rerank" the absolute top 50 candidates retrieved by the Bi-Encoder.

### 5. NLI (Natural Language Inference) & DeBERTa
This is the secret sauce for achieving "Zero-Hallucination."
- **What is NLI?** Natural Language Inference is a specific task in NLP where a model is given two sentences: a **Premise** and a **Hypothesis**. The model must determine if the Hypothesis is definitely true based on the Premise (Entailment), definitely false (Contradiction), or if there isn't enough information (Neutral).
- **How we use it:** In our pipeline, the **Premise** is the context chunks we retrieved from the database. The **Hypothesis** is the answer generated by the Mistral LLM. We run them both through the NLI model.
- **What is DeBERTa?** DeBERTa (Decoding-enhanced BERT with disentangled attention) is an advanced transformer architecture developed by Microsoft. It is currently the state-of-the-art model for NLI tasks. 
- **The Guard:** If the Mistral LLM generates an answer that sounds plausible but wasn't actually in the retrieved chunks, DeBERTa will score it with a high "Contradiction" or "Neutral" probability. Our pipeline sees this math, intercepts the hallucinated answer, and replaces it with a safe fallback ("I do not have sufficient reliable information to answer this").

---

## 🔬 Component Deep-Dive

### 1. Ingestion, Normalization, and Deduplication (`ingest.py`)
At massive scale, duplicate documents poison the vector space and lead to redundant context windows. 
- **MinHash LSH (Locality-Sensitive Hashing):** Before indexing, we use MinHash. By creating word-level 3-gram "shingles" of every document, we generate a highly compressed signature. If the Jaccard similarity of two signatures exceeds `0.85`, we drop the duplicate. This is $O(1)$ compared to comparing all vectors.
- **Sliding-Window Chunking:** Documents are split into chunks of `500` words with a `50`-word overlap. This prevents hard cut-offs that destroy semantic meaning across paragraphs.

### 2. Hybrid Indexing (`indexer.py`)
Semantic search (embeddings) is great for concepts, but terrible for exact keyword matching (e.g., serial numbers, specific names). We use a dual-index approach:
- **Dense Index (FAISS HNSW):** Chunks are embedded using `all-MiniLM-L6-v2`. FAISS HNSW (Hierarchical Navigable Small World) creates a graph-based index allowing sub-millisecond approximate nearest neighbor (ANN) retrieval across millions of vectors.
- **Sparse Index (BM25Okapi):** We build an inverted keyword index using BM25, which ranks chunks based on term frequency-inverse document frequency (TF-IDF). 

### 3. Retrieval & Fusion (`retriever.py`)
- **Reciprocal Rank Fusion (RRF):** Because BM25 scores (absolute) and Vector Cosine scores (normalized 0-1) cannot be mathematically added together directly, we merge them using RRF. The formula `1 / (k + rank)` ensures that chunks which rank highly in *both* systems bubble to the top.
- **Cross-Encoder Reranking:** Bi-Encoders (like MiniLM) map queries and docs to vectors separately. They are fast but miss deep linguistic nuance. A **Cross-Encoder** (`ms-marco-MiniLM-L-6-v2`) feeds the Query and Document into the transformer simultaneously, allowing self-attention mechanisms to map exact relationships. It is computationally heavy, so we only apply it to the top 50 fused candidates.

### 4. Multi-Factor Confidence Scoring (`confidence.py`)
Even the best reranker might return garbage if the corpus simply doesn't contain the answer. We calculate an absolute confidence score for every chunk before the LLM sees it:
- **Relevance:** The normalized Cross-Encoder score.
- **Freshness:** A time-decay multiplier. Older documents lose weight.
- **Trust:** Hardcoded multipliers based on domain authority (e.g., `.gov` > `.com`).
- **Agreement:** Checks if multiple independent chunks agree with each other conceptually.

If the top chunks do not exceed `CONFIDENCE_THRESHOLD = 0.45`, the pipeline short-circuits and refuses to answer.

### 5 & 6. Constrained Generation & Schema Enforcement (`generator.py`)
Naive RAG passes plain text to the LLM. We instead force the `mistral-large-latest` model to output a strict JSON schema.
- **Anchoring:** The schema forces the LLM to output an array of `citations`. For every claim it generates, it MUST extract an `exact_quote` from the context. 
- **Verification:** Before proceeding, the pipeline runs a simple string-matching algorithm to verify that the LLM's `exact_quote` actually exists in the provided context chunks. If it hallucinated a quote, we reject it.

### 7. The NLI Hallucination Guard (`hallucination_guard.py`)
This is the ultimate defense layer. LLMs are generative statistical engines; they *will* occasionally hallucinate regardless of prompt engineering.
- **Natural Language Inference (NLI):** We deploy a local classification model (`DeBERTa-v3-large-mnli`). 
- **Mechanism:** We set the retrieved chunks as the **Premise** and the LLM's generated answer as the **Hypothesis**.
- **Output:** DeBERTa outputs three probabilities: `Entailment`, `Neutral`, and `Contradiction`.
- If `Contradiction > 0.3` or `Entailment < 0.6`, the pipeline intercepts the LLM's answer and replaces it with a safe fallback: *"I do not have sufficient reliable information to answer this."*

### 8. Tiered Caching (`cache.py`)
LLM calls are slow and expensive.
- **Exact LRU Cache:** Catches identical queries immediately.
- **Semantic Cache:** If a user asks "How does photosynthesis operate?", we embed the query and check the cosine similarity against cached queries (e.g., "How does photosynthesis work?"). If similarity > `0.92`, we serve the cached answer instantly.

### 9. Continuous Evaluation (`evaluator.py`)
You cannot optimize what you cannot measure. The pipeline includes an evaluation suite.
- **Adversarial Tests:** We query the system with false premises (e.g., *"When did Einstein discover gravity?"* or *"What is the GDP of Atlantis?"*). A successful RAG pipeline *must* fail these tests gracefully by triggering the fallback.
- **Retrieval Recall:** Tests if the expected Wikipedia topics appear in the top 10 chunks for known queries.

### 10. Observability Tracing (`observability.py`)
Every component is wrapped in a `traced_span`. We log the millisecond latency, input summary, and output metadata for Cache, BM25, Vector, Rerank, NLI, and Generation. Traces are stored in a JSONL log for dashboarding.

---

## 🚀 Getting Started

### Prerequisites
You need Python 3.10+ and a Mistral API key.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set your API Key (Windows PowerShell)
$env:MISTRAL_API_KEY="your_api_key_here"

# 3. Launch the Streamlit Web App
# Note: On first run, it will automatically download the ML models, 
# scrape Wikipedia, chunk the text, and build the FAISS/BM25 indices.
streamlit run app.py
```

### Navigating the UI
When the web app opens at `http://localhost:8501`:
1. **Query Input**: Ask a complex question.
2. **Citations Tab**: View the exact chunks and verified quotes the LLM used.
3. **NLI Details**: See the exact mathematical probabilities of Entailment vs. Contradiction that DeBERTa calculated to guard against hallucinations.
4. **Full Trace**: Expand the trace timeline to see how long FAISS retrieval took versus Cross-Encoder reranking.
