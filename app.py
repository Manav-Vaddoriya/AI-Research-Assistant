"""
Clean Streamlit UI for Agentic RAG AI Research Scientist
Compatible with current orchestrator.run(query) backend
"""

import streamlit as st
import json
import os
import sys
from datetime import datetime

# Ensure root is in path
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

from orchestrator import run

# ======================================================
# Page Config
# ======================================================

st.set_page_config(
    page_title="Agentic AI Research Scientist",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ======================================================
# Styling
# ======================================================

st.markdown("""
<style>
.main-title {
    font-size: 3rem;
    font-weight: 800;
    background: linear-gradient(90deg, #4f46e5, #9333ea);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.sub-title {
    font-size: 1.2rem;
    color: #9ca3af;
    margin-bottom: 2rem;
}
.card {
    background: #111827;
    padding: 1rem;
    border-radius: 10px;
    border: 1px solid #1f2937;
}
.metric {
    font-size: 1.6rem;
    font-weight: 700;
}
</style>
""", unsafe_allow_html=True)

# ======================================================
# Session State
# ======================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None

# ======================================================
# Header
# ======================================================

st.markdown('<div class="main-title">🔬 Agentic AI Research Scientist</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Multi-Agent RAG over arXiv with LangGraph orchestration</div>',
    unsafe_allow_html=True
)

# ======================================================
# Sidebar
# ======================================================

st.sidebar.header("⚙️ Controls")

show_debug = st.sidebar.checkbox("Show Debug JSON", value=False)

st.sidebar.divider()

st.sidebar.markdown("### 📜 Query History")
if st.session_state.history:
    for h in reversed(st.session_state.history[-5:]):
        st.sidebar.markdown(f"- {h['query'][:40]}…")
else:
    st.sidebar.caption("No queries yet")

# ======================================================
# Query Input
# ======================================================

query = st.text_area(
    "Enter your research question",
    placeholder="e.g. What is the attention mechanism in transformers?",
    height=120
)

run_btn = st.button("🚀 Run Research", type="primary")

# ======================================================
# Execution
# ======================================================

if run_btn:
    if not query.strip():
        st.warning("Please enter a valid research question.")
    else:
        with st.spinner("Running multi-agent pipeline…"):
            try:
                result = run(query)
            except Exception as e:
                st.error(f"❌ Error while running pipeline: {e}")
                st.stop()

        st.session_state.last_result = result
        st.session_state.history.append({
            "query": query,
            "timestamp": datetime.now().isoformat()
        })


# ======================================================
# Results
# ======================================================

if st.session_state.last_result:
    result = st.session_state.last_result

    st.divider()
    st.subheader("🧠 Synthesized Answer")

    st.markdown(result.get("response", "No response generated."))

    # --------------------------------------------------
    # Metrics
    # --------------------------------------------------

    m1, m2, m3, m4 = st.columns(4)

    with m1:
        st.metric("Papers", len(result.get("papers", [])))
    with m2:
        st.metric("Tokens Used", result["metrics"].get("tokens_used", 0))
    with m3:
        st.metric("Latency (ms)", result["metrics"].get("total_latency_ms", 0))
    with m4:
        st.metric(
            "Hallucination",
            "Yes" if result.get("hallucination_detected") else "No"
        )

    # --------------------------------------------------
    # Papers
    # --------------------------------------------------

    st.subheader("📄 Retrieved Papers")

    if result.get("papers"):
        for paper in result["papers"]:
            with st.expander(paper.get("title", "Unknown Title")):
                st.markdown(f"**Authors:** {', '.join(paper.get('authors', [])[:5])}")
                st.markdown(f"**Year:** {paper.get('year')}")
                st.markdown(f"**arXiv:** {paper.get('arxiv_url')}")
                st.markdown("**Abstract:**")
                st.write(paper.get("abstract", "")[:800])
    else:
        st.info("No papers retrieved.")

    # --------------------------------------------------
    # Agent Calls
    # --------------------------------------------------

    st.subheader("🤖 Agent Execution")

    st.json(result.get("agent_calls", {}))

    # --------------------------------------------------
    # Citations
    # --------------------------------------------------

    st.subheader("📌 Citations")

    if result.get("citations"):
        for c in result["citations"]:
            st.markdown(
                f"- **{c.get('title')}** ({c.get('year')}) — "
                f"{', '.join(c.get('authors', [])[:3])}"
            )
    else:
        st.info("No explicit citations extracted.")

    # --------------------------------------------------
    # Debug
    # --------------------------------------------------

    if show_debug:
        st.subheader("🛠 Debug Output")
        st.json(result)

# ======================================================
# Footer
# ======================================================

st.divider()
st.caption("Agentic RAG Research Scientist • LangGraph • arXiv • Groq")
