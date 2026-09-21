import os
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
    try:
        loader = GenericLoader(
            YoutubeAudioLoader([url], save_dir),
            FasterWhisperParser()
        )
        youtube_docs = loader.load()
        print(f"Successfully loaded {len(youtube_docs)} documents from YouTube.")
        return youtube_docs
    except Exception as e:
        print(f"Error loading YouTube content from {url}: {e}")
        raise e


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
    vectordb = Chroma.from_documents(
        documents=chunked_docs,
        embedding=embeddings_instance,
        persist_directory=persist_directory
    )
    # Newer chromadb auto-persists; call persist safely if present
    if hasattr(vectordb, "persist"):
        try:
            vectordb.persist()
        except Exception:
            pass

    return {
        "status": "success",
        "chunks_count": len(chunked_docs),
        "documents_count": len(documents),
        "persist_directory": persist_directory
    }


def ingest_all_documents(
    youtube_url: Optional[str] = None,
    youtube_save_dir: str = config.YOUTUBE_AUDIO_SAVE_DIRECTORY,
    pdf_directory: str = config.PDF_SOURCE_DIRECTORY,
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
        try:
            yt_docs = load_youtube_content(youtube_url.strip(), youtube_save_dir)
            combined_docs.extend(yt_docs)
        except Exception as e:
            print(f"Warning: YouTube ingestion failed: {e}")

    # 2. Load PDF content
    pdf_docs = load_pdf_content(pdf_directory)
    combined_docs.extend(pdf_docs)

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