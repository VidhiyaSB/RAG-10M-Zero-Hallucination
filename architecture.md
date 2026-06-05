# Zero-Hallucination RAG Pipeline Architecture

![Architecture Visualization](./architecture_diagram.png)

Below is the detailed architectural flow of the 10-component RAG pipeline, from ingestion to generation with hallucination safeguards.

```mermaid
graph TD
    %% Define Styles
    classDef ingest fill:#1e293b,stroke:#3b82f6,stroke-width:2px,color:#fff
    classDef retrieve fill:#1e293b,stroke:#8b5cf6,stroke-width:2px,color:#fff
    classDef generate fill:#1e293b,stroke:#f59e0b,stroke-width:2px,color:#fff
    classDef guard fill:#1e293b,stroke:#ef4444,stroke-width:2px,color:#fff
    classDef support fill:#1e293b,stroke:#10b981,stroke-width:2px,color:#fff

    %% Components
    subgraph Data Ingestion & Indexing
        A1[1. Ingestion & Normalization\nWikipedia Fetcher + MinHash Dedup]:::ingest
        A2[2. Hybrid Indexing\nFAISS HNSW + BM25]:::ingest
    end

    subgraph Query Processing & Retrieval
        B1[User Query]:::retrieve
        B2[9. Cache Layer\nExact Match & Semantic Sim]:::support
        B3[Hybrid Retrieval\nVector Search + BM25 Search]:::retrieve
        B4[3. RRF Fusion & Reranking\nCross-Encoder]:::retrieve
        B5[4. Confidence Scoring\nFreshness, Trust, Relevance]:::retrieve
    end

    subgraph Generation & Validation
        C1[5 & 6. Constrained Generation\nMistral LLM + JSON Citations]:::generate
        C2[7. Hallucination Guard\nDeBERTa NLI Entailment]:::guard
        C3[Fallback Mechanism]:::guard
        C4[Validated Answer]:::generate
    end

    subgraph Observability & Evaluation
        D1[10. Observability Tracer\nLatency & JSON Logs]:::support
        D2[8. Continuous Evaluator\nAdversarial & Faithfulness Tests]:::support
    end

    %% Flow
    A1 --> A2
    A2 -.-> B3
    
    B1 --> B2
    B2 -- Cache Miss --> B3
    B2 -- Cache Hit --> C4
    B3 --> B4
    B4 --> B5
    B5 --> C1
    
    C1 --> C2
    C2 -- Contradiction / Low Score --> C3
    C2 -- Pass Entailment --> C4
    C4 -.-> B2
    
    %% Support connections
    B1 -.-> D1
    C4 -.-> D1
    C4 -.-> D2
```

## Component Breakdown

1. **Ingestion & Normalization**: Connects to data sources (Wikipedia), normalizes text, deduplicates using MinHash, and slices documents into semantic sliding-window chunks.
2. **Hybrid Indexing**: Converts chunks into dense vectors using Sentence Transformers and stores them in FAISS (HNSW), while simultaneously building a sparse BM25 index for exact keyword matching.
3. **Fusion & Reranking**: Combines sparse and dense results using Reciprocal Rank Fusion (RRF), then re-scores the top candidates with an expensive Cross-Encoder model for ultimate semantic precision.
4. **Confidence Scoring**: Assigns a multi-variable confidence score to retrieved chunks (weighing relevance, source freshness, domain trust, and chunk agreement) and filters out low-confidence context.
5. **Constrained Generation & Citations**: Prompts the `mistral-large-latest` LLM to answer the query strictly using the provided context, enforcing a JSON schema that mandates extracting exact quote citations.
6. **Hallucination Guard (NLI)**: A specialized secondary model (DeBERTa-v3) that runs Natural Language Inference. It treats the generated answer as a hypothesis and the source chunks as the premise, rejecting the answer if it contradicts the sources or fails to entail them.
7. **Tiered Caching**: Stores exact query matches (LRU) and uses semantic embeddings to catch conceptually identical queries, avoiding LLM calls for repeated concepts.
8. **Observability**: Wraps every step in a trace span, logging latencies, inputs, and outputs to a JSONL file.
9. **Evaluation Suite**: Runs automated adversarial queries (e.g., false premises) to ensure the fallback mechanism is triggered when no valid context exists.
