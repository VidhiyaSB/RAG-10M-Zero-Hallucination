"""
RAG Pipeline — Streamlit Web Interface
Premium UI for the Zero-Hallucination RAG Pipeline.
"""

import streamlit as st
import json
import time
import html as html_module


def _escape(text: str) -> str:
    """Escape text for safe HTML rendering — prevents XSS while preserving line breaks."""
    if not text:
        return ""
    safe = html_module.escape(str(text))
    # Preserve paragraph breaks and newlines for readable rendering
    safe = safe.replace("\n\n", "<br/><br/>")
    safe = safe.replace("\n", "<br/>")
    return safe

# ─────────────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Pipeline · Zero Hallucination",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* Google-style modern dark theme overrides */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Hero header */
    .hero-title {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }

    .hero-subtitle {
        font-size: 1rem;
        color: #888;
        margin-bottom: 1.5rem;
    }

    /* Answer card */
    .answer-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #334155;
        border-radius: 16px;
        padding: 1.5rem 2rem;
        margin: 1rem 0;
        box-shadow: 0 4px 24px rgba(0,0,0,0.3);
    }

    .answer-text {
        font-size: 1.1rem;
        line-height: 1.8;
        color: #e2e8f0;
    }

    /* Fallback card */
    .fallback-card {
        background: linear-gradient(135deg, #2d1b1b 0%, #3d1f1f 100%);
        border: 1px solid #dc2626;
        border-radius: 16px;
        padding: 1.5rem 2rem;
        margin: 1rem 0;
    }

    /* Citation chip */
    .citation-chip {
        display: inline-block;
        background: #1e293b;
        border: 1px solid #475569;
        border-radius: 8px;
        padding: 0.4rem 0.8rem;
        margin: 0.3rem;
        font-size: 0.85rem;
        color: #94a3b8;
    }

    .citation-chip .verified {
        color: #4ade80;
    }

    .citation-chip .unverified {
        color: #f87171;
    }

    /* Metric cards */
    .metric-row {
        display: flex;
        gap: 1rem;
        margin: 1rem 0;
    }

    .metric-card {
        background: #1e293b;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        flex: 1;
        text-align: center;
        border: 1px solid #334155;
    }

    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #818cf8;
    }

    .metric-label {
        font-size: 0.75rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* Chunk card */
    .chunk-card {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin: 0.5rem 0;
    }

    /* Pipeline status indicator */
    .status-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
    }

    .status-ok { background: #065f46; color: #6ee7b7; }
    .status-fallback { background: #7c2d12; color: #fdba74; }
    .status-error { background: #7f1d1d; color: #fca5a5; }

    /* Trace timeline */
    .trace-step {
        border-left: 2px solid #475569;
        padding: 0.5rem 0 0.5rem 1.2rem;
        margin-left: 0.5rem;
        position: relative;
    }

    .trace-step::before {
        content: '';
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background: #818cf8;
        position: absolute;
        left: -6px;
        top: 0.7rem;
    }

    div[data-testid="stSidebar"] {
        background: #0f172a;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Pipeline Initialization (Cached)
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_pipeline():
    """Load and initialize the RAG pipeline (cached across reruns)."""
    from pipeline import RAGPipeline
    pipeline = RAGPipeline()
    pipeline.initialize()
    return pipeline


def get_pipeline():
    """Get or create the pipeline instance."""
    if "pipeline" not in st.session_state:
        with st.spinner("🔄 Initializing RAG Pipeline... (loading models & indices)"):
            st.session_state.pipeline = load_pipeline()
    return st.session_state.pipeline


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
def render_sidebar():
    """Render the sidebar with controls and stats.
    
    Returns (threshold, enable_cache, cache_stats_placeholder).
    The placeholder is updated AFTER the query runs so stats are always current.
    """
    with st.sidebar:
        st.markdown("### ⚙️ Pipeline Controls")

        # Confidence threshold
        threshold = st.slider(
            "Confidence Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.45,
            step=0.05,
            help="Minimum confidence score for retrieved chunks. Higher = stricter, more fallbacks.",
        )

        # Cache toggle
        enable_cache = st.toggle("Enable Cache", value=True, help="Toggle exact + semantic query caching.")

        st.divider()

        # Corpus stats
        st.markdown("### 📊 Corpus Stats")
        pipeline = get_pipeline()
        stats = pipeline.get_corpus_stats()
        col1, col2 = st.columns(2)
        col1.metric("Documents", stats.get("num_documents", 0))
        col2.metric("Chunks", stats.get("num_chunks", 0))

        # Cache stats — use a placeholder so we can update AFTER queries run
        cache_placeholder = st.empty()

        if st.button("🗑️ Clear Cache", use_container_width=True):
            pipeline.clear_cache()
            st.toast("Cache cleared!", icon="🗑️")

        st.divider()

        # Eval suite
        st.markdown("### 🧪 Evaluation")
        if st.button("▶ Run Full Eval Suite", use_container_width=True, type="primary"):
            st.session_state.run_eval = True

        st.divider()
        st.markdown(
            "<div style='text-align:center; color:#64748b; font-size:0.75rem;'>"
            "RAG Pipeline v1.0<br/>Mistral · FAISS · BM25<br/>Zero Hallucination Architecture"
            "</div>",
            unsafe_allow_html=True,
        )

        return threshold, enable_cache, cache_placeholder


def update_cache_stats(placeholder):
    """Render live cache stats into the sidebar placeholder.
    
    Called AFTER the query runs so hit counters are up-to-date.
    """
    pipeline = get_pipeline()
    cache_stats = pipeline.get_cache_stats()
    exact = cache_stats.get("exact_cache", {})
    semantic = cache_stats.get("semantic_cache", {})

    with placeholder.container():
        st.markdown("### 💾 Cache Stats")
        col1, col2 = st.columns(2)
        col1.metric("Exact Hits", exact.get("hits", 0))
        col2.metric("Semantic Hits", semantic.get("hits", 0))

        exact_rate = exact.get("hit_rate", 0) * 100
        sem_rate = semantic.get("hit_rate", 0) * 100
        st.caption(f"Exact hit rate: {exact_rate:.1f}% · Semantic hit rate: {sem_rate:.1f}%")


# ─────────────────────────────────────────────
# Main Content
# ─────────────────────────────────────────────
def render_header():
    """Render the hero header."""
    st.markdown('<div class="hero-title">🔬 Zero-Hallucination RAG Pipeline</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-subtitle">'
        '10-component production architecture · Mistral LLM · Hybrid BM25+Vector retrieval · NLI validation'
        '</div>',
        unsafe_allow_html=True,
    )


def render_answer(result: dict):
    """Render the answer card."""
    validated = result.get("validation", {}).get("validated", False)
    answer = result.get("answer", "")

    if validated and answer:
        # Success answer — escape LLM output to prevent XSS
        safe_answer = _escape(answer)
        status_html = '<span class="status-badge status-ok">✓ Validated</span>'
        st.markdown(
            f'<div class="answer-card">'
            f'{status_html}'
            f'<div class="answer-text" style="margin-top:0.8rem;">{safe_answer}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        # Fallback — escape all dynamic content
        reason = _escape(result.get("validation", {}).get("reason", "Unknown"))
        safe_answer = _escape(answer) if answer else "Insufficient evidence found."
        st.markdown(
            f'<div class="fallback-card">'
            f'<span class="status-badge status-fallback">⚠ Fallback Triggered</span>'
            f'<div class="answer-text" style="margin-top:0.8rem;">{safe_answer}</div>'
            f'<div style="margin-top:0.8rem; font-size:0.85rem; color:#f87171;">Reason: {reason}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


def render_citations(result: dict):
    """Render citation chips."""
    citations = result.get("citations", [])
    if not citations:
        return

    st.markdown("#### 📎 Citations")
    for i, c in enumerate(citations):
        verified = c.get("verified", False)
        icon = "✓" if verified else "✗"
        color_class = "verified" if verified else "unverified"
        source = c.get("source", "Unknown")
        claim = c.get("claim", "")
        quote = c.get("exact_quote", "")

        with st.expander(f"[{i+1}] {source} — {claim[:80]}{'...' if len(claim)>80 else ''}", expanded=False):
            st.markdown(f"**Claim:** {claim}")
            st.markdown(f"**Source:** {source}")
            st.markdown(f"**Exact Quote:** _{quote}_")
            match_ratio = c.get("match_ratio", 0)
            st.progress(match_ratio, text=f"Match ratio: {match_ratio:.1%}")
            if verified:
                st.success("Citation verified ✓")
            else:
                st.warning("Citation could not be verified")


def render_retrieved_chunks(result: dict):
    """Render retrieved context chunks."""
    chunks = result.get("retrieved_chunks", [])
    if not chunks:
        return

    st.markdown("#### 📄 Retrieved Chunks")
    for i, chunk in enumerate(chunks):
        score = chunk.get("confidence_score", 0)
        rerank = chunk.get("rerank_score", 0)
        title = chunk.get("doc_title", "Unknown")
        text = chunk.get("text", "")

        with st.expander(
            f"Chunk {i+1}: {title} (conf: {score:.3f}, rerank: {rerank:.2f})",
            expanded=(i == 0),
        ):
            col1, col2, col3 = st.columns(3)
            col1.metric("Confidence", f"{score:.3f}")
            col2.metric("Rerank Score", f"{rerank:.2f}")
            col3.metric("Chunk ID", chunk.get("chunk_id", "?"))

            st.markdown(f"**Source:** [{title}]({chunk.get('source_url', '#')})")
            st.text_area(f"chunk_text_{i}", text, height=150, disabled=True, label_visibility="collapsed")


def render_trace(result: dict):
    """Render the observability trace timeline."""
    trace = result.get("trace", {})
    if not trace:
        return

    st.markdown("#### 🔍 Pipeline Trace")

    total_ms = trace.get("total_duration_ms", 0)
    status = trace.get("status", "unknown")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Latency", f"{total_ms:.0f}ms")
    col2.metric("Status", status.upper())
    col3.metric("Trace ID", trace.get("trace_id", "?")[:12])

    spans = trace.get("spans", [])
    for span in spans:
        name = span.get("span_name", "?")
        dur = span.get("duration_ms")
        if dur is None:
            dur = 0
        s_status = span.get("status", "?")
        icon = "✅" if s_status == "ok" else "❌" if s_status == "error" else "⏳"

        with st.expander(f"{icon} {name} — {dur:.1f}ms", expanded=False):
            col1, col2 = st.columns(2)
            col1.markdown(f"**Input:** {span.get('input_summary', 'N/A')}")
            col2.markdown(f"**Output:** {span.get('output_summary', 'N/A')}")
            if span.get("metadata"):
                st.json(span["metadata"])
            if span.get("error"):
                st.error(span["error"])


def render_nli_details(result: dict):
    """Render NLI validation details."""
    nli = result.get("nli_result")
    if not nli:
        return

    st.markdown("#### 🛡️ NLI Hallucination Check")

    col1, col2, col3 = st.columns(3)
    col1.metric("Entailment", f"{nli.get('entailment_score', 0):.3f}")
    col2.metric("Contradiction", f"{nli.get('contradiction_score', 0):.3f}")
    col3.metric("Neutral", f"{nli.get('neutral_score', 0):.3f}")

    verdict = nli.get("verdict", "unknown")
    if verdict == "pass":
        st.success(f"Verdict: PASS — {nli.get('reason', '')}")
    else:
        st.error(f"Verdict: FAIL — {nli.get('reason', '')}")


def render_eval_results():
    """Run and render evaluation suite results."""
    from evaluator import run_full_evaluation

    pipeline = get_pipeline()

    with st.spinner("Running evaluation suite... this may take a few minutes."):
        report = run_full_evaluation(pipeline)

    st.markdown("### 🧪 Evaluation Report")

    # Summary metrics
    summary = report.get("overall_summary", {})
    col1, col2, col3 = st.columns(3)
    col1.metric("Adversarial Pass Rate", f"{summary.get('adversarial_pass_rate', 0)*100:.1f}%")
    col2.metric("Faithfulness Pass Rate", f"{summary.get('faithfulness_pass_rate', 0)*100:.1f}%")
    col3.metric("Retrieval Recall@10", f"{summary.get('retrieval_recall_at_10', 0)*100:.1f}%")

    # Detailed results
    tabs = st.tabs(["Adversarial Tests", "Faithfulness Tests", "Retrieval Recall"])

    with tabs[0]:
        adv = report.get("adversarial", {})
        for r in adv.get("results", []):
            icon = "✅" if r["passed"] else "❌"
            st.markdown(f"{icon} **{r['query']}**")
            st.caption(f"Expected: {r['expected']} | Got fallback: {r['got_fallback']} | {r['reason']}")

    with tabs[1]:
        faith = report.get("faithfulness", {})
        for r in faith.get("results", []):
            icon = "✅" if r["passed"] else "❌"
            st.markdown(f"{icon} **{r['query']}**")
            st.caption(f"Answer: {r['has_answer']} | Validated: {r['is_validated']} | Citations: {r['has_citations']}")
            if r.get("answer_preview"):
                st.text(f"  → {r['answer_preview']}")

    with tabs[2]:
        rec = report.get("retrieval_recall", {})
        for r in rec.get("results", []):
            icon = "✅" if r["topic_found"] else "❌"
            st.markdown(f"{icon} **{r['query']}** → Expected: {r['expected_topic']}")
            st.caption(f"Retrieved: {', '.join(r.get('retrieved_titles', []))}")


# ─────────────────────────────────────────────
# Main App
# ─────────────────────────────────────────────
def main():
    """Main Streamlit application."""
    threshold, enable_cache, cache_placeholder = render_sidebar()
    render_header()

    # Query input
    query = st.text_input(
        "Ask a question",
        placeholder="e.g., How does photosynthesis work? · What is CRISPR? · Explain quantum computing.",
        label_visibility="collapsed",
    )

    # Sample queries
    st.markdown("**Try:** ", unsafe_allow_html=True)
    sample_cols = st.columns(4)
    samples = [
        "What is the theory of relativity?",
        "How does DNA replication work?",
        "What are black holes?",
        "When did Einstein discover gravity?",  # adversarial!
    ]
    for col, sample in zip(sample_cols, samples):
        if col.button(sample, use_container_width=True):
            query = sample

    # ─── Input Validation ───
    MAX_QUERY_LENGTH = 500
    if query and len(query) > MAX_QUERY_LENGTH:
        st.warning(f"⚠️ Query too long ({len(query)} chars). Max is {MAX_QUERY_LENGTH}.")
        query = query[:MAX_QUERY_LENGTH]

    # Execute query
    if query:
        pipeline = get_pipeline()

        with st.spinner("🔍 Running pipeline..."):
            start = time.time()
            result = pipeline.query(
                query,
                confidence_threshold=threshold,
                enable_cache=enable_cache,
            )
            elapsed = time.time() - start

        # Update cache stats in sidebar AFTER query (so hit counts are current)
        update_cache_stats(cache_placeholder)

        # Show pipeline error if one occurred
        if result.get("error"):
            st.error(f"⚠️ Pipeline Error: {result['error']}")

        # Quick stats bar
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Latency", f"{elapsed*1000:.0f}ms")
        col2.metric("Confidence", result.get("confidence", "N/A"))
        validated = result.get("validation", {}).get("validated", False)
        col3.metric("Validated", "✓ Yes" if validated else "✗ No")
        col4.metric("Citations", len(result.get("citations", [])))

        # Answer
        render_answer(result)

        # Detailed panels
        tab1, tab2, tab3, tab4 = st.tabs([
            "📎 Citations",
            "📄 Retrieved Chunks",
            "🛡️ NLI Details",
            "🔍 Full Trace",
        ])

        with tab1:
            render_citations(result)
        with tab2:
            render_retrieved_chunks(result)
        with tab3:
            render_nli_details(result)
        with tab4:
            render_trace(result)

    # Always render cache stats (even when no query runs, so sidebar isn't empty)
    if not query:
        update_cache_stats(cache_placeholder)

    # Eval suite (triggered from sidebar)
    if st.session_state.get("run_eval"):
        st.session_state.run_eval = False
        st.divider()
        render_eval_results()


if __name__ == "__main__":
    main()
