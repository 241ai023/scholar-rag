# ScholarRAG

Ask questions about PDF textbooks and YouTube lectures. Check each answer against numbered passages, inspect retrieval without calling Groq, or export a study session as Markdown.

## Run locally

Use Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/). Install FFmpeg for lecture audio. The first run downloads the multilingual E5-large embedding model. Allow extra disk space and memory for local speech recognition.

```sh
git clone https://github.com/by-shafan/scholar-rag.git
cd scholar-rag
uv sync --locked
uv run streamlit run app.py
```

For chat, create a local `.env` file containing `GROQ_API_KEY=your_key_here` and restart Streamlit. Keep the key private. Select a model enabled for your Groq account or enter its ID under **Custom...**. Without a key, you can still index documents and inspect the retrieval sandbox.

## Try it

1. In **Knowledge Base**, add a text-based PDF up to 50 MB. Scanned pages require OCR first. Alternatively, enter an HTTPS YouTube link for a lecture you have permission to process.
2. In **Retrieval Sandbox**, search for a phrase in the document. Check the filename, page and passage. Lower distance means a closer match. Distance does not measure answer accuracy.
3. In **Academic QA**, ask a question, then try a follow-up such as “How does it work?” Expand the passages to check numbered references. The model can make mistakes.
4. Export the conversation before clearing it. Clearing chat leaves the shared local index intact.

## How it works

```mermaid
flowchart TD
  A[PDF pages] --> C[Split text]
  B[Lecture audio] --> W[Whisper transcript]
  W --> C
  C --> D[E5 embeddings]
  D --> E[(Local Chroma index)]
  Q[Question] --> R[Retrieve distinct passages]
  E --> R
  R --> S[Sandbox]
  R --> G[Groq chat]
  H[Recent session history] --> G
  G --> O[Stream answer and show sources]
```

- **app.py** handles Streamlit controls, cached resources, streaming and exports.
- **ingest.py** stages PDFs, transcribes lectures and updates chunks by source. Repeating an unchanged upload skips embedding existing chunks. Sync the PDF folder once to replace older random IDs for matching source paths. Files removed or renamed on disk can leave old sources in the index.
- **rag.py** prepares retrieval queries, removes duplicate passage text and builds prompts with up to six previous messages. References are numbered separately for each answer.
- **config.py** sets paths, embedding model and chunk sizes. Use a fresh index directory when switching embedding models.

## Privacy and storage

PDFs are saved in `data/` and vectors and extracted passages in `docs/chroma/`. Uploading a PDF with the same name replaces the local copy. Back up important files. A failed indexing run may leave the file and index out of sync. Retry **Sync PDF folder**. The local index is shared by sessions. Use this app in a trusted environment.

Chat sends the question, selected passages and recent conversation to Groq. Avoid sensitive material. Check documents and local configuration before committing changes.

## Verification

```sh
python -m compileall -q app.py config.py ingest.py rag.py
python -m unittest discover -v
```

The offline tests use simulated storage and loaders. They cover repeat indexing, replacement, failed writes, upload validation, transcription failure, retrieval and history limits. For a live check, upload the same PDF twice, verify that the second run adds zero passages, then check an answer against the original page.

See [LICENSE](LICENSE) for the MIT license.
