import os
import time
from datetime import datetime
from typing import List, Dict, Any, Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

# LangGraph and LangChain imports
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings

from config import config
import ingest

load_dotenv()

# Read API Key strictly from the environment/.env
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="ScholarRAG Studio",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# SCOPED MODERN DESIGN SYSTEM (CSS)
# ==========================================
CUSTOM_CSS = """
<style>
/* Modern Fonts & Global Reset */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

/* Header Container */
.hero-container {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.5rem 0 1.25rem 0;
    border-bottom: 1px solid rgba(148, 163, 184, 0.12);
    margin-bottom: 1.5rem;
}
.hero-title {
    font-size: 2.2rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    background: linear-gradient(135deg, #3b82f6 0%, #8b5cf6 50%, #ec4899 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
    line-height: 1.2;
}
.hero-subtitle {
    font-size: 0.95rem;
    color: #94a3b8;
    margin-top: 0.25rem;
}

/* Status Indicator Pill in Header */
.pulse-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 14px;
    border-radius: 9999px;
    font-size: 0.8rem;
    font-weight: 600;
    backdrop-filter: blur(8px);
}
.pulse-badge.active {
    background: rgba(16, 185, 129, 0.1);
    color: #10b981;
    border: 1px solid rgba(16, 185, 129, 0.25);
}
.pulse-badge.warning {
    background: rgba(245, 158, 11, 0.1);
    color: #f59e0b;
    border: 1px solid rgba(245, 158, 11, 0.25);
}
.pulse-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background-color: currentColor;
    box-shadow: 0 0 8px currentColor;
}

/* Metric Cards Refinement */
[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(255, 255, 255, 0.04) 0%, rgba(255, 255, 255, 0.01) 100%);
    border: 1px solid rgba(148, 163, 184, 0.12);
    padding: 16px 20px;
    border-radius: 14px;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.04);
    transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
}
[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    border-color: rgba(99, 102, 241, 0.4);
    box-shadow: 0 8px 25px rgba(99, 102, 241, 0.08);
}
[data-testid="stMetricLabel"] {
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94a3b8 !important;
}
[data-testid="stMetricValue"] {
    font-size: 1.6rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em;
}

/* Citation & Source Badges */
.citation-container {
    background: linear-gradient(145deg, rgba(59, 130, 246, 0.05) 0%, rgba(139, 92, 246, 0.03) 100%);
    border: 1px solid rgba(59, 130, 246, 0.2);
    border-radius: 12px;
    padding: 12px 16px;
    margin-top: 14px;
}
.badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    margin-top: 4px;
}
.badge-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    background: rgba(59, 130, 246, 0.1);
    color: #60a5fa;
    border: 1px solid rgba(59, 130, 246, 0.25);
    padding: 3px 10px;
    border-radius: 6px;
    font-size: 0.78rem;
    font-weight: 600;
}
.score-pill-high {
    background: rgba(16, 185, 129, 0.12);
    color: #34d399;
    border: 1px solid rgba(16, 185, 129, 0.25);
    padding: 3px 10px;
    border-radius: 6px;
    font-size: 0.78rem;
    font-weight: 600;
}
.score-pill-med {
    background: rgba(245, 158, 11, 0.12);
    color: #fbbf24;
    border: 1px solid rgba(245, 158, 11, 0.25);
    padding: 3px 10px;
    border-radius: 6px;
    font-size: 0.78rem;
    font-weight: 600;
}

/* Chunk Accordion Item */
.chunk-card {
    background: rgba(255, 255, 255, 0.02);
    border: 1px solid rgba(148, 163, 184, 0.12);
    border-left: 3px solid #3b82f6;
    border-radius: 0 10px 10px 0;
    padding: 12px 16px;
    margin-bottom: 10px;
    font-size: 0.88rem;
    line-height: 1.6;
}

/* Quick Starter Cards */
.starter-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 12px;
    margin-bottom: 1.5rem;
}
.starter-card {
    background: rgba(255, 255, 255, 0.02);
    border: 1px solid rgba(148, 163, 184, 0.15);
    border-radius: 12px;
    padding: 14px 16px;
    cursor: pointer;
    transition: all 0.2s ease;
}
.starter-card:hover {
    background: rgba(59, 130, 246, 0.06);
    border-color: rgba(59, 130, 246, 0.4);
    transform: translateY(-2px);
}
.starter-icon {
    font-size: 1.2rem;
    margin-bottom: 6px;
}
.starter-text {
    font-size: 0.85rem;
    color: #cbd5e1;
    font-weight: 500;
    line-height: 1.4;
}

/* Sidebar Sections */
.sidebar-section {
    padding: 12px 0;
    border-bottom: 1px solid rgba(148, 163, 184, 0.1);
}
.sidebar-label {
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #94a3b8;
    margin-bottom: 8px;
}

/* Smooth Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.15);
    padding-bottom: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px 8px 0 0;
    padding: 8px 16px;
    font-weight: 600;
    font-size: 0.9rem;
}

/* Code & Markdown Details */
pre, code {
    font-family: 'JetBrains Mono', monospace !important;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ==========================================
# PERFORMANCE & CACHING LAYER
# ==========================================

@st.cache_resource(show_spinner=False)
def get_embeddings_model(model_name: str) -> HuggingFaceEmbeddings:
    """Caches the heavy HuggingFace embedding model to prevent reload on rerun."""
    return HuggingFaceEmbeddings(model_name=model_name)


@st.cache_resource(show_spinner=False)
def get_vector_store(_embed_func, persist_dir: str):
    """Caches the Chroma vector store instance."""
    if not os.path.exists(persist_dir):
        return None
    try:
        return Chroma(
            persist_directory=persist_dir,
            embedding_function=_embed_func
        )
    except Exception as e:
        st.error(f"Error loading ChromaDB: {e}")
        return None


@st.cache_resource(show_spinner=False)
def get_chat_model(model_name: str, temperature: float, max_tokens: int, api_key: str):
    """Caches the ChatGroq model instance."""
    return ChatGroq(
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        groq_api_key=api_key,
        streaming=True
    )


@st.cache_resource(show_spinner=False)
def get_langgraph_app(_model_instance):
    """Builds and caches the compiled LangGraph workflow with conversation memory."""
    def call_model(state: MessagesState):
        system_prompt = (
            "You are an authoritative, helpful academic assistant specializing in embedded systems and computer engineering. "
            "Use the provided retrieved context pieces to answer the question accurately, concisely, and with technical rigor. "
            "If the context does not provide sufficient evidence to answer, state that transparently. "
            "Format your answer cleanly with bullet points or code snippets where appropriate."
        )
        messages = [SystemMessage(content=system_prompt)] + state["messages"]
        response = _model_instance.invoke(messages)
        return {"messages": response}

    workflow = StateGraph(state_schema=MessagesState)
    workflow.add_node("model", call_model)
    workflow.add_edge(START, "model")

    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)


@st.cache_data(ttl=15, show_spinner=False)
def get_collection_stats(persist_dir: str) -> Dict[str, Any]:
    """Retrieves live chunk metrics from the persisted Chroma database."""
    try:
        import chromadb
        if not os.path.exists(persist_dir):
            return {"count": 0, "collections": []}
        client = chromadb.PersistentClient(path=persist_dir)
        colls = client.list_collections()
        total_chunks = 0
        names = []
        for c in colls:
            names.append(c.name)
            coll = client.get_collection(c.name)
            total_chunks += coll.count()
        return {"count": total_chunks, "collections": names}
    except Exception:
        return {"count": 0, "collections": []}


@st.cache_data(ttl=15, show_spinner=False)
def get_source_documents_list(data_dir: str) -> List[Dict[str, Any]]:
    """Inspects the source documents directory for files and file details."""
    if not os.path.exists(data_dir):
        return []
    docs = []
    for f in os.listdir(data_dir):
        if f.lower().endswith(".pdf"):
            fp = os.path.join(data_dir, f)
            stat = os.stat(fp)
            docs.append({
                "filename": f,
                "size_mb": round(stat.st_size / (1024 * 1024), 2),
                "modified": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
                "path": fp
            })
    return docs


# ==========================================
# SESSION STATE INITIALIZATION
# ==========================================
if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"session_{int(time.time())}"
if "query_input" not in st.session_state:
    st.session_state.query_input = ""


# ==========================================
# SIDEBAR CONTROLS & SETTINGS (CLEAN UX)
# ==========================================
with st.sidebar:
    st.markdown("### 🎓 ScholarRAG Engine")

    # System Status Pill (Backend-driven)
    stats = get_collection_stats(config.CHROMA_PERSIST_DIRECTORY)
    if stats["count"] > 0 and GROQ_API_KEY:
        st.markdown(
            f'<div class="pulse-badge active"><span class="pulse-dot"></span>Chroma DB Ready ({stats["count"]} chunks)</div>',
            unsafe_allow_html=True
        )
    elif not GROQ_API_KEY:
        st.markdown(
            '<div class="pulse-badge warning"><span class="pulse-dot"></span>Missing GROQ_API_KEY in .env</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<div class="pulse-badge warning"><span class="pulse-dot"></span>Vector Store Empty</div>',
            unsafe_allow_html=True
        )

    st.markdown("---")
    st.markdown('<div class="sidebar-label">Model Configuration</div>', unsafe_allow_html=True)

    # LLM Model Selector
    model_options = [
        "qwen/qwen3.8-27b",
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "mixtral-8x7b-32768",
        "Custom..."
    ]
    selected_model = st.selectbox("LLM Architecture", model_options, index=0)
    if selected_model == "Custom...":
        llm_model_name = st.text_input("Enter Groq Model ID", value="qwen/qwen3.8-27b")
    else:
        llm_model_name = selected_model

    # Hyperparameter Sliders
    temperature = st.slider(
        "Temperature (Creativity)",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.05,
        help="0.0 provides deterministic, fact-grounded academic answers."
    )
    top_k = st.slider(
        "Retrieval Top-K Contexts",
        min_value=1,
        max_value=10,
        value=3,
        step=1,
        help="Number of relevant document chunks retrieved per query."
    )
    max_tokens = st.slider(
        "Max Output Length",
        min_value=100,
        max_value=2048,
        value=512,
        step=64
    )

    st.markdown("---")
    st.markdown('<div class="sidebar-label">Session Controls</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        if st.button("🧹 Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.thread_id = f"session_{int(time.time())}"
            st.toast("Conversation cleared", icon="🧹")
            st.rerun()
    with c2:
        if st.button("🔄 Sync Cache", use_container_width=True):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.toast("Cache flushed & synchronized", icon="🔄")
            st.rerun()

    # Chat Export Option
    if st.session_state.messages:
        st.markdown("<br>", unsafe_allow_html=True)
        transcript_lines = [
            f"# Academic QA Session Transcript ({datetime.now().strftime('%Y-%m-%d %H:%M')})\n"
        ]
        for m in st.session_state.messages:
            role_label = "Student" if m["role"] == "user" else "Assistant"
            transcript_lines.append(f"### {role_label}\n{m['content']}\n")
        st.download_button(
            "📥 Export Chat (.md)",
            data="\n".join(transcript_lines),
            file_name=f"qa_notes_{int(time.time())}.md",
            mime="text/markdown",
            use_container_width=True
        )

    st.markdown(
        "<div style='margin-top: 36px; font-size: 0.72rem; color: #64748b; text-align: center;'>"
        "ScholarRAG • LangChain + LangGraph • ChromaDB • Groq</div>",
        unsafe_allow_html=True
    )


# ==========================================
# INITIALIZE MODELS & VECTOR STORE
# ==========================================
embeddings = get_embeddings_model(config.EMBEDDING_MODEL_NAME)
vectordb = get_vector_store(embeddings, config.CHROMA_PERSIST_DIRECTORY)

chat_model = None
langgraph_app = None
if GROQ_API_KEY:
    try:
        chat_model = get_chat_model(llm_model_name, temperature, max_tokens, GROQ_API_KEY)
        langgraph_app = get_langgraph_app(chat_model)
    except Exception as e:
        st.sidebar.error(f"Error initializing ChatGroq: {e}")


# ==========================================
# HERO HEADER & LIVE KPI METRIC CARDS
# ==========================================
st.markdown(
    """
    <div class="hero-container">
        <div>
            <h1 class="hero-title">ScholarRAG Studio</h1>
            <div class="hero-subtitle">High-fidelity academic document & lecture intelligence powered by LangGraph, ChromaDB, and Groq.</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# Metric Strip
source_files = get_source_documents_list(config.PDF_SOURCE_DIRECTORY)
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.metric(
        label="Indexed Chunks",
        value=f"{stats['count']:,}",
        delta="Chroma Active" if stats['count'] > 0 else "Empty"
    )
with m2:
    st.metric(
        label="Knowledge Files",
        value=len(source_files),
        delta=f"{sum(f['size_mb'] for f in source_files):.1f} MB" if source_files else "0 MB"
    )
with m3:
    st.metric(
        label="Embedding Engine",
        value=config.EMBEDDING_MODEL_NAME.split('/')[-1]
    )
with m4:
    short_model = llm_model_name.split('/')[-1] if '/' in llm_model_name else llm_model_name
    st.metric(
        label="Active LLM",
        value=short_model,
        delta="Online" if GROQ_API_KEY else "Needs .env Key"
    )

st.markdown("<br>", unsafe_allow_html=True)


# ==========================================
# WORKFLOW TABS
# ==========================================
tab_chat, tab_knowledge, tab_sandbox = st.tabs([
    "💬 Academic QA Assistant",
    "📚 Knowledge Base & Ingestion",
    "🔍 Retrieval Sandbox & Explainability"
])

# -------------------------------------------------------------
# TAB 1: ACADEMIC QA ASSISTANT
# -------------------------------------------------------------
with tab_chat:
    if not GROQ_API_KEY:
        st.warning("⚠️ `GROQ_API_KEY` is not set in `.env`. Please add your key to `.env` to enable AI responses.")

    # Starter prompts shown when conversation is empty
    if not st.session_state.messages:
        st.markdown("**💡 Explore Common Topics:**")
        starter_data = [
            ("⚡ Architecture", "What is an embedded system and what are its core hardware/software characteristics?"),
            ("⏱️ Real-Time Systems", "Explain the critical differences between hard, firm, and soft real-time constraints."),
            ("🧠 Memory & Buses", "What are common memory management techniques and bus architectures used in microcontrollers?")
        ]
        s_cols = st.columns(len(starter_data))
        for i, (tag, query_text) in enumerate(starter_data):
            with s_cols[i]:
                if st.button(f"{tag}\n\n{query_text}", key=f"starter_btn_{i}", use_container_width=True):
                    st.session_state.query_input = query_text
                    st.rerun()

    # Display past conversation history
    for msg in st.session_state.messages:
        avatar = "👤" if msg["role"] == "user" else "🎓"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"], unsafe_allow_html=True)
            if "citations" in msg and msg["citations"]:
                with st.expander("📑 View Grounding Passages & Relevance Scores", expanded=False):
                    for cit in msg["citations"]:
                        score_val = cit.get("score")
                        if score_val is not None:
                            conf = max(0, min(100, int(100 / (1 + score_val))))
                            pill_class = "score-pill-high" if conf >= 70 else "score-pill-med"
                            score_label = f"Match Score: {conf}% (Dist: {score_val:.3f})"
                        else:
                            pill_class = "score-pill-med"
                            score_label = ""

                        st.markdown(
                            f'<div class="chunk-card">'
                            f'<div class="badge-row">'
                            f'<span class="badge-pill">📄 {cit["doc"]}</span>'
                            f'<span class="badge-pill">📖 Page {cit["page"]}</span>'
                            f'<span class="{pill_class}">{score_label}</span>'
                            f'</div>'
                            f'<div style="margin-top: 8px; color: #cbd5e1;">{cit["text"]}</div>'
                            f'</div>',
                            unsafe_allow_html=True
                        )

    # Chat input & submission handling
    prompt_from_input = st.chat_input("Ask a question about your embedded systems knowledge base...")
    active_prompt = prompt_from_input or (st.session_state.query_input if st.session_state.query_input else None)

    if active_prompt:
        if st.session_state.query_input:
            st.session_state.query_input = ""

        if not GROQ_API_KEY:
            st.error("⚠️ `GROQ_API_KEY` is missing in `.env`. Please provide it to proceed.")
            st.stop()

        if vectordb is None or stats["count"] == 0:
            st.error("⚠️ Vector store is empty. Please run ingestion under the 'Knowledge Base' tab.")
            st.stop()

        # Render user message
        st.session_state.messages.append({"role": "user", "content": active_prompt})
        with st.chat_message("user", avatar="👤"):
            st.markdown(active_prompt)

        # Assistant response synthesis with real-time streaming
        with st.chat_message("assistant", avatar="🎓"):
            with st.spinner("Retrieving knowledge passages..."):
                try:
                    # 1. Similarity search
                    docs = vectordb.similarity_search_with_score(active_prompt, k=top_k)
                    
                    citations_data = []
                    context_chunks = []
                    
                    for doc_tuple in docs:
                        chunk_doc = doc_tuple[0]
                        chunk_score = float(doc_tuple[1])
                        src = os.path.basename(chunk_doc.metadata.get("source", "Unknown"))
                        page = chunk_doc.metadata.get("page", "N/A")
                        text_content = chunk_doc.page_content.strip()
                        
                        citations_data.append({
                            "doc": src,
                            "page": page,
                            "score": chunk_score,
                            "text": text_content
                        })
                        context_chunks.append(text_content)

                    combined_context = "\n\n---\n\n".join(context_chunks)

                    # 2. Prepare streaming LLM messages
                    sys_prompt = (
                        "You are an authoritative academic assistant specializing in embedded systems. "
                        "Use the provided context to answer the question thoroughly and concisely. "
                        "Cite specific facts from the context. If you cannot answer based on the context, state that clearly."
                    )
                    prompt_messages = [
                        SystemMessage(content=sys_prompt),
                        HumanMessage(content=f"Context:\n{combined_context}\n\nQuestion: {active_prompt}")
                    ]

                except Exception as e:
                    st.error(f"Error during context retrieval: {e}")
                    st.stop()

            # Stream generation in real time
            def stream_response():
                for chunk in chat_model.stream(prompt_messages):
                    if chunk.content:
                        yield chunk.content

            ai_reply = st.write_stream(stream_response())

            # 3. Format grounded citation box
            unique_sources = list(dict.fromkeys(c["doc"] for c in citations_data))
            unique_pages = list(dict.fromkeys(str(c["page"]) for c in citations_data if c["page"] != "N/A"))
            sources_str = ", ".join(unique_sources) if unique_sources else "N/A"
            pages_str = ", ".join(unique_pages[:5]) if unique_pages else "N/A"
            
            best_score = min([c["score"] for c in citations_data]) if citations_data else None
            best_conf = max(0, min(100, int(100 / (1 + best_score)))) if best_score is not None else 0

            citation_html = (
                f'<div class="citation-container">'
                f'<div><strong style="font-size: 0.85rem; color: #94a3b8;">GROUNDING EVIDENCE</strong></div>'
                f'<div class="badge-row">'
                f'<span class="badge-pill">📄 {sources_str}</span>'
                f'<span class="badge-pill">📖 Pages: {pages_str}</span>'
                f'<span class="score-pill-high">Match Quality: {best_conf}%</span>'
                f'</div>'
                f'</div>'
            )
            st.markdown(citation_html, unsafe_allow_html=True)

            # Expandable details
            with st.expander("📑 View Grounding Passages & Relevance Scores", expanded=False):
                for cit in citations_data:
                    score_val = cit.get("score")
                    conf = max(0, min(100, int(100 / (1 + score_val)))) if score_val is not None else 0
                    pill_class = "score-pill-high" if conf >= 70 else "score-pill-med"
                    st.markdown(
                        f'<div class="chunk-card">'
                        f'<div class="badge-row">'
                        f'<span class="badge-pill">📄 {cit["doc"]}</span>'
                        f'<span class="badge-pill">📖 Page {cit["page"]}</span>'
                        f'<span class="{pill_class}">Match Score: {conf}% (Dist: {cit["score"]:.3f})</span>'
                        f'</div>'
                        f'<div style="margin-top: 8px; color: #cbd5e1;">{cit["text"]}</div>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

            # Persist to session state
            full_content = f"{ai_reply}\n\n{citation_html}"
            st.session_state.messages.append({
                "role": "assistant",
                "content": full_content,
                "citations": citations_data
            })


# -------------------------------------------------------------
# TAB 2: KNOWLEDGE BASE & INGESTION
# -------------------------------------------------------------
with tab_knowledge:
    st.subheader("📂 Document Management & Ingestion Pipeline")
    st.markdown(
        "Expand your knowledge base by uploading PDF textbooks or transcribing YouTube lectures into ChromaDB."
    )

    col_upload, col_yt = st.columns(2)

    with col_upload:
        st.markdown("#### 📄 Upload PDF Documents")
        uploaded_files = st.file_uploader(
            "Drop PDF textbooks or lecture notes here",
            type=["pdf"],
            accept_multiple_files=True
        )
        if uploaded_files:
            if st.button("📥 Ingest Uploaded PDFs", type="primary", use_container_width=True):
                with st.status("Processing and indexing documents...", expanded=True) as status:
                    saved_count = 0
                    os.makedirs(config.PDF_SOURCE_DIRECTORY, exist_ok=True)
                    for uf in uploaded_files:
                        dest_path = os.path.join(config.PDF_SOURCE_DIRECTORY, uf.name)
                        with open(dest_path, "wb") as f:
                            f.write(uf.getbuffer())
                        saved_count += 1
                        status.write(f"Saved: `{uf.name}`")

                    status.write("Generating chunk embeddings with E5-Large...")
                    res = ingest.ingest_all_documents(
                        pdf_directory=config.PDF_SOURCE_DIRECTORY,
                        persist_directory=config.CHROMA_PERSIST_DIRECTORY,
                        embeddings_instance=embeddings
                    )
                    status.update(
                        label=f"Ingestion Complete! {res['chunks_count']} total chunks now indexed.",
                        state="complete"
                    )
                st.cache_data.clear()
                st.cache_resource.clear()
                st.toast(f"Successfully indexed {saved_count} PDF(s)!", icon="✅")
                st.rerun()

    with col_yt:
        st.markdown("#### 🎥 Ingest YouTube Lecture / Video")
        yt_url_input = st.text_input(
            "YouTube Video URL",
            value=config.YOUTUBE_VIDEO_URL,
            placeholder="https://www.youtube.com/watch?v=..."
        )
        if st.button("🎙️ Transcribe & Ingest Video Audio", use_container_width=True):
            if not yt_url_input.strip():
                st.warning("Please enter a valid YouTube URL.")
            else:
                with st.status("Transcribing YouTube audio via FasterWhisper...", expanded=True) as status:
                    try:
                        status.write("Downloading audio stream via yt-dlp...")
                        status.write("Running local Whisper speech-to-text neural model...")
                        res = ingest.ingest_all_documents(
                            youtube_url=yt_url_input.strip(),
                            youtube_save_dir=config.YOUTUBE_AUDIO_SAVE_DIRECTORY,
                            pdf_directory=config.PDF_SOURCE_DIRECTORY,
                            persist_directory=config.CHROMA_PERSIST_DIRECTORY,
                            embeddings_instance=embeddings
                        )
                        status.update(
                            label=f"YouTube ingestion complete! Total chunks: {res['chunks_count']}",
                            state="complete"
                        )
                        st.cache_data.clear()
                        st.cache_resource.clear()
                        st.toast("YouTube lecture transcript indexed!", icon="🎉")
                        st.rerun()
                    except Exception as e:
                        status.update(label="YouTube Ingestion Failed", state="error")
                        st.error(f"Error during YouTube transcription: {e}")

    st.markdown("---")
    st.subheader("📋 Active Knowledge Base Library")

    if source_files:
        df_files = pd.DataFrame(source_files)[["filename", "size_mb", "modified"]]
        df_files.columns = ["Document Name", "Size (MB)", "Last Modified"]
        st.dataframe(df_files, use_container_width=True, hide_index=True)
    else:
        st.info(f"No PDF documents currently found in `{config.PDF_SOURCE_DIRECTORY}`.")

    with st.expander("🛠️ Maintenance: Rebuild Vector Store", expanded=False):
        st.warning("Re-indexing re-reads all files and regenerates all embeddings from scratch.")
        if st.button("⚠️ Re-index Entire Knowledge Base", use_container_width=True):
            with st.status("Re-indexing vector embeddings...", expanded=True) as status:
                res = ingest.ingest_all_documents(
                    pdf_directory=config.PDF_SOURCE_DIRECTORY,
                    persist_directory=config.CHROMA_PERSIST_DIRECTORY,
                    embeddings_instance=embeddings
                )
                status.update(
                    label=f"Done! {res['chunks_count']} chunks indexed.",
                    state="complete"
                )
            st.cache_data.clear()
            st.cache_resource.clear()
            st.toast("Knowledge base re-indexed successfully!", icon="🚀")
            st.rerun()


# -------------------------------------------------------------
# TAB 3: RETRIEVAL SANDBOX & EXPLAINABILITY
# -------------------------------------------------------------
with tab_sandbox:
    st.subheader("🔍 Semantic Retrieval Diagnostic Sandbox")
    st.markdown(
        "Directly test semantic search against your ChromaDB index without querying Groq. "
        "Inspect raw chunk text, cosine distance scores, and page alignments."
    )

    s_col1, s_col2 = st.columns([3, 1])
    with s_col1:
        test_query = st.text_input(
            "Diagnostic Query",
            placeholder="e.g. Memory management units in microcontroller architectures"
        )
    with s_col2:
        test_k = st.number_input("Top Chunks", min_value=1, max_value=15, value=4)

    if test_query.strip():
        if vectordb is None:
            st.warning("ChromaDB vector store is currently unavailable.")
        else:
            with st.spinner("Searching vector space..."):
                raw_results = vectordb.similarity_search_with_score(test_query, k=test_k)
                
                if not raw_results:
                    st.info("No matching chunks retrieved.")
                else:
                    st.success(f"Retrieved {len(raw_results)} chunks for: *'{test_query}'*")
                    
                    # Overview table with Match Confidence Percentage
                    summary_rows = []
                    for rank, (doc, score) in enumerate(raw_results, start=1):
                        conf = max(0, min(100, int(100 / (1 + float(score)))))
                        summary_rows.append({
                            "Rank": rank,
                            "Document": os.path.basename(doc.metadata.get("source", "N/A")),
                            "Page": doc.metadata.get("page", "N/A"),
                            "Match Score": f"{conf}%",
                            "Distance": round(float(score), 4),
                            "Content Excerpt": doc.page_content[:180].replace("\n", " ") + "..."
                        })
                    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

                    st.markdown("#### 📑 Full Chunk Inspection")
                    for rank, (doc, score) in enumerate(raw_results, start=1):
                        conf = max(0, min(100, int(100 / (1 + float(score)))))
                        with st.expander(
                            f"Chunk #{rank} | {os.path.basename(doc.metadata.get('source', 'N/A'))} | Page {doc.metadata.get('page', 'N/A')} (Match: {conf}%, Dist: {score:.4f})",
                            expanded=(rank == 1)
                        ):
                            st.code(doc.page_content, language="markdown")
                            st.json(doc.metadata)
