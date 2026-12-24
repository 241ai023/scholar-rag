"""Offline regression tests. No API keys, network or model downloads required."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Item
from unittest.mock import MagicMock, patch

import rag

# Stub optional model/loader imports only when the ML stack isn't installed.
try:
    import ingest
except ModuleNotFoundError as exc:
    if exc.name != "langchain_community":
        raise
    imports = [
        "langchain_community.document_loaders", "langchain.text_splitter",
        "langchain_community.document_loaders.generic",
        "langchain_community.document_loaders.parsers.audio",
        "langchain_community.document_loaders.blob_loaders.youtube_audio",
        "langchain_community.embeddings", "langchain_community.vectorstores",
    ]
    with patch.dict(sys.modules, {name: MagicMock() for name in imports}):
        import ingest


def doc(text, source="data/book.pdf", page=0):
    return Item(page_content=text, metadata={"source": source, "page": page})


class Store:
    def __init__(self):
        self.rows = {}

    def get(self, where, include):
        return {"ids": [k for k, d in self.rows.items() if d.metadata["source"] == where["source"]]}

    def add_documents(self, docs, ids):
        self.rows.update(zip(ids, docs))

    def delete(self, ids):
        for key in ids:
            del self.rows[key]


class TestScholar(unittest.TestCase):
    def test_repeat(self):
        store = Store()
        self.assertEqual(ingest.sync_chunks(store, [doc("one")]), 1)
        self.assertEqual(ingest.sync_chunks(store, [doc("one")]), 0)
        self.assertEqual(len(store.rows), 1)

    def test_replace_one_source(self):
        store = Store()
        ingest.sync_chunks(store, [doc("old"), doc("two"), doc("other", "b.pdf")])
        ingest.sync_chunks(store, [doc("new")])
        self.assertCountEqual([d.page_content for d in store.rows.values()], ["new", "other"])

    def test_write_failure_preserves_old(self):
        store = Store()
        ingest.sync_chunks(store, [doc("old")])
        with patch.object(store, "add_documents", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                ingest.sync_chunks(store, [doc("new")])
        self.assertEqual(next(iter(store.rows.values())).page_content, "old")

    def test_invalid_pdf(self):
        for name, data in [("../x.pdf", b"%PDF-"), ("x.pdf", b"fake"), ("x.txt", b"%PDF-")]:
            with self.assertRaises(ValueError):
                ingest.read_upload(name, data)

    def test_empty_upload_preserves_file(self):
        with TemporaryDirectory() as folder, patch.object(ingest.config, "PDF_SOURCE_DIRECTORY", folder):
            path = Path(folder, "book.pdf")
            path.write_bytes(b"original")
            with patch.object(ingest, "load_single_pdf", return_value=[doc(" ")]):
                with self.assertRaises(ValueError):
                    ingest.read_upload("book.pdf", b"%PDF-")
            self.assertEqual(path.read_bytes(), b"original")

    def test_transcription_error(self):
        with patch.object(ingest, "load_youtube_content", side_effect=ValueError):
            with self.assertRaises(ValueError):
                ingest.ingest_all_documents(youtube_url="https://youtu.be/example", pdf_directory=None)

    def test_follow_up(self):
        store = MagicMock()
        store.similarity_search_with_score.return_value = [(doc("A"), .1), (doc("A"), .2), (doc("B"), .3)]
        history = [{"role": "user", "content": "Explain RAM"}]
        passages = rag.retrieve(store, "How does it work?", history, 2)
        self.assertIn("RAM", store.similarity_search_with_score.call_args.args[0])
        self.assertEqual([p["text"] for p in passages], ["A", "B"])
        self.assertIn("[1] book.pdf · Page 1", rag.messages("Why?", history, passages)[-1][1])

    def test_no_evidence(self):
        store = MagicMock()
        store.similarity_search_with_score.return_value = [(doc(" "), .12)]
        self.assertEqual(rag.retrieve(store, "Question", [], 4), [])

    def test_history_bound(self):
        messages = rag.messages("Next", [{"role": "user", "content": "a"*1500}]*10, [])
        self.assertEqual(len(messages), 8)
        self.assertEqual(len(messages[1][1]), 1200)


if __name__ == "__main__":
    unittest.main()
