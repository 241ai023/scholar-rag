# 🎓 ScholarRAG

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.45+-FF4B4B.svg)](https://streamlit.io)
[![LangChain](https://img.shields.io/badge/LangChain-0.3+-green.svg)](https://www.langchain.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-orange.svg)](https://langchain-ai.github.io/langgraph/)
[![Groq](https://img.shields.io/badge/Groq-Ultra--Fast%20Inference-f55036.svg)](https://groq.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**ScholarRAG** is a high-performance, responsive Retrieval-Augmented Generation (RAG) studio designed for deep academic document and lecture comprehension. Powered by **LangGraph**, **ChromaDB**, **intfloat/multilingual-e5-large**, and **Groq** ultra-fast LLM inference.

---

## 🌟 Key Features

* **💬 Real-Time Streaming Academic QA**: Conversational interface with token-by-token streaming, topic starter chips, and conversation export to Markdown.
* **📑 Transparent Grounding & Citations**: Automatic citation badges with source document name, page numbers, normalized Match Quality percentage, and expandable chunk inspection.
* **📂 In-App Document Ingestion**: Drag-and-drop PDF upload directly in the web UI, plus automated YouTube lecture audio transcription via `FasterWhisper`.
* **🔍 Diagnostic Retrieval Sandbox**: Test semantic search directly against ChromaDB vector space without invoking the LLM, enabling zero-token evaluation of retrieval quality.
* **⚡ High Performance Caching**: Embeddings model, vector store connections, and LangGraph pipelines are cached in memory via `@st.cache_resource`, ensuring instantaneous interactions on reruns.
* **🎨 Modern Scoped Design System**: Polished glassmorphic metric cards, responsive mobile/desktop layout, and accessible color-coded badges.

---

## 🏗️ Architecture Overview

```
User Query ──► Vector Similarity Search (ChromaDB + E5-Large)
                     │
                     ▼
             Top-K Context Chunks & Scores
                     │
                     ▼
             LangGraph StateGraph Workflow (MemorySaver Checkpointer)
                     │
                     ▼
             ChatGroq (Ultra-Fast LLM Inference: Qwen / LLaMA 3.3)
                     │
                     ▼
             Real-Time Token Streaming with Citation Grounding Badges
```

---

## 📋 Prerequisites

This project is configured for fast package management with [`uv`](https://docs.astral.sh/uv/):

```bash
# Install uv (macOS / Linux):
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install uv (Windows PowerShell):
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

*(Alternatively, you can use standard `pip` or `conda` with Python 3.11+).*

---

## 🚀 Quickstart Guide

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/scholar-rag.git
cd scholar-rag
```

### 2. Set Up Virtual Environment & Dependencies
```bash
# Create and activate environment using uv:
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install locked dependencies:
uv sync
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and add your Groq API key:
```bash
cp .env.example .env
```
Inside `.env`:
```env
GROQ_API_KEY="your_groq_api_key_here"
```
*(Get a free API key at [console.groq.com](https://console.groq.com/)).*

### 4. Run Data Ingestion (Optional)
If you have documents already placed in `data/`, you can ingest them from the CLI:
```bash
uv run ingest.py
```
*(You can also upload PDFs directly inside the Streamlit web application).*

### 5. Launch the Streamlit Studio
```bash
uv run streamlit run app.py
```
The application will launch at `http://localhost:8501`.

---

## 📁 Repository Structure

```
.
├── app.py                 # Main Streamlit web application & LangGraph pipeline
├── config.py              # Centralized configuration (model, paths, chunk sizes)
├── ingest.py              # Modular document ingestion (PDF & YouTube transcription)
├── data/                  # Source documents directory (place PDFs here)
├── docs/                  # Runtime directory (persisted Chroma vector store & audio)
│   ├── chroma/            # Persisted ChromaDB embeddings (git-ignored)
│   └── youtube/           # Cached YouTube audio files (git-ignored)
├── pyproject.toml         # Dependency specifications & project metadata
├── uv.lock                # Locked dependency tree
├── .env.example           # Template for environment secrets
├── .gitignore             # Protection rules for secrets, DB, and temporary caches
└── README.md              # Documentation
```

---

## ⚙️ Configuration Options

Adjust parameters in [`config.py`](config.py) or dynamically in the Streamlit sidebar:

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `EMBEDDING_MODEL_NAME` | `intfloat/multilingual-e5-large` | Hugging Face embedding model |
| `CHUNK_SIZE` | `2028` | Recursive splitter character chunk size |
| `CHUNK_OVERLAP` | `250` | Character overlap between adjacent chunks |
| `Retrieval Top-K` | `3` | Number of context chunks retrieved per turn |
| `LLM Model` | `qwen/qwen3.8-27b` | Groq LLM architecture |

---

## 🛡️ Security & Privacy Notice

* `.env` is ignored by `.gitignore` by default. **Never commit your live API keys to version control.**
* Vector store databases (`docs/chroma`) and downloaded audio (`docs/youtube`) are automatically ignored to prevent bloating repository size.

---

## 📄 License

Distributed under the [MIT License](LICENSE).
