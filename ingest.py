import os
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from urllib.parse import urlsplit

_INDEX_LOCK = RLock()

from typing import Optional, List, Dict, Any

from langchain_community.document_loaders.generic import GenericLoader
from langchain_community.document_loaders.parsers.audio import FasterWhisperParser
from langchain_community.document_loaders.blob_loaders.youtube_audio import YoutubeAudioLoader

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from config import config


def load_youtube_content(url: str, save_dir: str = config.YOUTUBE_AUDIO_SAVE_DIRECTORY) -> List[Any]:
    """
    Loads audio from a YouTube URL, transcribes it using FasterWhisperParser,
    and returns the loaded documents.
    """
    print(f"Starting YouTube content loading from: {url}")
    os.makedirs(save_dir, exist_ok=True)
    if urlsplit(url).hostname not in {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"} or urlsplit(url).scheme != "https":
        raise ValueError("Use an HTTPS YouTube video link.")
    # The audio loader scans its entire directory. Isolate each download.
    with TemporaryDirectory(dir=save_dir) as folder:
        docs = GenericLoader(YoutubeAudioLoader([url], folder), FasterWhisperParser()).load()
    if not any(doc.page_content.strip() for doc in docs):
        raise ValueError("No speech was transcribed.")
    for doc in docs:
        doc.metadata = {"source": url}
    return docs


def read_upload(name, data):
    """Parse a staged PDF before replacing a local source file."""
    if (not name or any(c in name for c in "/\\:") or not name.lower().endswith(".pdf")
            or len(data) > 50 * 1024**2 or not bytes(data[:5]) == b"%PDF-"):
        raise ValueError("Choose a valid PDF up to 50 MB with a plain filename.")
    target = Path(config.PDF_SOURCE_DIRECTORY) / name
    with TemporaryDirectory(dir=target.parent) as folder:
        staged = Path(folder) / "upload.pdf"
        staged.write_bytes(data)
        pages = load_single_pdf(str(staged))
        if not any(page.page_content.strip() for page in pages):
            raise ValueError("No extractable text. Run OCR first.")
        for page in pages:
            page.metadata = {"source": str(target), "page": page.metadata["page"]}
        staged.replace(target)
    return pages


def sync_chunks(store, chunks):
    """Upsert changed chunks first, then retire stale IDs for this source only."""
    groups = {}
    for chunk in chunks:
        groups.setdefault(chunk.metadata["source"], []).append(chunk)
    added = 0
    with _INDEX_LOCK:
        for source, parts in groups.items():
            old = set(store.get(where={"source": source}, include=[])["ids"])
            desired = {}
            for i, part in enumerate(parts):
                key = (source, part.metadata.get("page"), i, part.page_content)
                desired[sha256(repr(key).encode()).hexdigest()] = part
            pending = [key for key in desired if key not in old]
            for start in range(0, len(pending), 128):
                batch = pending[start:start + 128]
                store.add_documents([desired[key] for key in batch], ids=batch)
            stale = old.difference(desired)
            if stale:
                store.delete(ids=list(stale))
            added += len(pending)
    return added


def load_pdf_content(pdf_directory: str = config.PDF_SOURCE_DIRECTORY) -> List[Any]:
    """
    Loads PDF documents from a specified directory and returns them as a list of pages.
    """
    print(f"Starting PDF document loading from '{pdf_directory}'...")
    if not os.path.exists(pdf_directory):
        os.makedirs(pdf_directory, exist_ok=True)
        return []

    all_pdf_docs = []
    for filename in os.listdir(pdf_directory):
        if filename.lower().endswith(".pdf"):
            filepath = os.path.join(pdf_directory, filename)
            try:
                loader = PyPDFLoader(filepath)
                pages = loader.load()
                all_pdf_docs.extend(pages)
            except Exception as e:
                print(f"Error loading {filepath}: {e}")

    return all_pdf_docs


def load_single_pdf(filepath: str) -> List[Any]:
    """
    Loads pages from a single PDF file.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    loader = PyPDFLoader(filepath)
    return loader.load()


def split_and_embed_documents(
    documents: List[Any],
    persist_directory: str = config.CHROMA_PERSIST_DIRECTORY,
    embedding_model_name: str = config.EMBEDDING_MODEL_NAME,
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
    embeddings_instance: Optional[HuggingFaceEmbeddings] = None,
) -> Dict[str, Any]:
    """
    Splits documents into chunks, generates embeddings, and persists to Chroma vector DB.
    """
    if not documents:
        return {"chunks_count": 0, "status": "No documents provided"}

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunked_docs = splitter.split_documents(documents)

    if embeddings_instance is None:
        embeddings_instance = HuggingFaceEmbeddings(model_name=embedding_model_name)

    os.makedirs(persist_directory, exist_ok=True)
    if not chunked_docs:
        raise ValueError("No readable passages found.")
    vectordb = Chroma(embedding_function=embeddings_instance, persist_directory=persist_directory)
    added = sync_chunks(vectordb, chunked_docs)
    return {
        "status": "success",
        "added": added,
        "chunks_count": len(chunked_docs),
        "documents_count": len(documents),
        "persist_directory": persist_directory
    }


def ingest_all_documents(
    youtube_url: Optional[str] = None,
    youtube_save_dir: str = config.YOUTUBE_AUDIO_SAVE_DIRECTORY,
    pdf_directory: Optional[str] = config.PDF_SOURCE_DIRECTORY,
    persist_directory: str = config.CHROMA_PERSIST_DIRECTORY,
    embeddings_instance: Optional[HuggingFaceEmbeddings] = None,
) -> Dict[str, Any]:
    """
    Orchestrates the loading of YouTube and PDF documents, combines them,
    splits them into chunks, generates embeddings, and creates/persists a
    Chroma vector database.
    """
    print("\n--- Starting overall document ingestion process ---")
    combined_docs = []

    # 1. Load YouTube content if provided
    if youtube_url and youtube_url.strip():
        combined_docs.extend(load_youtube_content(youtube_url.strip(), youtube_save_dir))

    if pdf_directory is not None:
        combined_docs.extend(load_pdf_content(pdf_directory))

    if not combined_docs:
        print("No documents (PDF or YouTube) were loaded. Exiting ingestion.")
        return {"status": "empty", "chunks_count": 0, "documents_count": 0}

    res = split_and_embed_documents(
        documents=combined_docs,
        persist_directory=persist_directory,
        embedding_model_name=config.EMBEDDING_MODEL_NAME,
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        embeddings_instance=embeddings_instance
    )
    print("--- Document ingestion process complete ---")
    return res


if __name__ == "__main__":
    ingest_all_documents(
        youtube_url=config.YOUTUBE_VIDEO_URL,
        youtube_save_dir=config.YOUTUBE_AUDIO_SAVE_DIRECTORY,
        pdf_directory=config.PDF_SOURCE_DIRECTORY,
        persist_directory=config.CHROMA_PERSIST_DIRECTORY
    )
