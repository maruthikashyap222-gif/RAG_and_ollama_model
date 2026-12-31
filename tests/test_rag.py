import unittest
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

from docx import Document as WordDocument
from pinecone import EmbedQuery, PineconeError
from pypdf import PdfWriter

import rag


class FakeMatch(dict):
    score = 0.91


class FakeDocuments:
    def __init__(self, existing_ids=(), upsert_result=None, delete_error=None):
        self.existing_ids = list(existing_ids)
        self.upsert_result = upsert_result
        self.delete_error = delete_error
        self.upserted_documents = []
        self.deleted_ids = []
        self.list_calls = []
        self.upsert_namespaces = []
        self.delete_namespaces = []

    def list(self, *, namespace, prefix):
        self.list_calls.append((namespace, prefix))
        return (
            SimpleNamespace(id=document_id)
            for document_id in self.existing_ids
            if document_id.startswith(prefix)
        )

    def batch_upsert(self, *, namespace, documents, batch_size, show_progress):
        self.upsert_namespaces.append((namespace, batch_size, show_progress))
        self.upserted_documents.extend(documents)
        if self.upsert_result is not None:
            return self.upsert_result
        return SimpleNamespace(
            has_errors=False,
            successful_item_count=len(documents),
        )

    def delete(self, *, namespace, ids):
        self.delete_namespaces.append(namespace)
        if self.delete_error:
            raise self.delete_error
        self.deleted_ids.extend(ids)


class FailedBatchResult:
    has_errors = True
    successful_item_count = 0

    def __str__(self):
        return "mocked partial failure"


class RagTests(unittest.TestCase):
    def test_extracts_utf8_text_and_rejects_empty_or_unsupported_files(self):
        self.assertEqual(
            rag.extract_document_text("notes.txt", b"\xef\xbb\xbfHello"),
            "Hello",
        )
        with self.assertRaisesRegex(rag.DocumentProcessingError, "empty"):
            rag.extract_document_text("empty.txt", b"")
        with self.assertRaisesRegex(rag.DocumentProcessingError, "unsupported"):
            rag.extract_document_text("notes.md", b"hello")

    def test_extracts_csv_rows_with_column_names(self):
        content = b"question,answer\r\nHow does it work?,It retrieves context.\r\n"

        text = rag.extract_document_text("faq.csv", content)

        self.assertEqual(
            text,
            "question: How does it work? | answer: It retrieves context.",
        )

    def test_rejects_csv_with_invalid_encoding_or_no_rows(self):
        with self.assertRaisesRegex(rag.DocumentProcessingError, "UTF-8 CSV"):
            rag.extract_document_text("faq.csv", b"\xff")
        with self.assertRaisesRegex(rag.DocumentProcessingError, "No extractable text"):
            rag.extract_document_text("faq.csv", b" \r\n,\r\n")

    def test_rejects_text_files_with_invalid_encoding(self):
        with self.assertRaisesRegex(rag.DocumentProcessingError, "UTF-8"):
            rag.extract_document_text("notes.txt", b"\xff")

    def test_extracts_docx_paragraphs_and_table_text(self):
        document = WordDocument()
        document.add_paragraph("Document paragraph.")
        table = document.add_table(rows=1, cols=1)
        table.cell(0, 0).text = "Table cell."
        buffer = BytesIO()
        document.save(buffer)

        text = rag.extract_document_text("guide.docx", buffer.getvalue())

        self.assertIn("Document paragraph.", text)
        self.assertIn("Table cell.", text)

    def test_reports_pdf_with_no_extractable_text(self):
        writer = PdfWriter()
        writer.add_blank_page(width=72, height=72)
        buffer = BytesIO()
        writer.write(buffer)

        with self.assertRaisesRegex(rag.DocumentProcessingError, "No extractable text"):
            rag.extract_document_text("blank.pdf", buffer.getvalue())

    def test_splits_text_with_bounded_overlapping_chunks(self):
        text = "First sentence has useful detail. " * 60
        chunks = rag.split_text_into_chunks(text, chunk_size=120, overlap=20)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(0 < len(chunk) <= 120 for chunk in chunks))
        self.assertTrue(any(
            set(previous.split()) & set(following.split())
            for previous, following in zip(chunks, chunks[1:])
        ))

    def test_rejects_invalid_chunk_settings(self):
        with self.assertRaises(ValueError):
            rag.split_text_into_chunks("content", chunk_size=10, overlap=10)

    def test_same_filename_gets_a_stable_ascii_id_prefix(self):
        self.assertEqual(
            rag.source_prefix("folder\\Guide.PDF"),
            rag.source_prefix("guide.pdf"),
        )
        self.assertRegex(rag.source_prefix("guide.pdf"), r"^document-[0-9a-f]{20}-$")

    def test_replacing_document_removes_only_its_obsolete_chunks(self):
        prefix = rag.source_prefix("guide.txt")
        documents = FakeDocuments(
            existing_ids=[f"{prefix}00001", f"{prefix}00008", "unrelated-id"]
        )
        index = SimpleNamespace(documents=documents)

        count = rag.index_document(index, "documents", "guide.txt", b"Updated text.")

        self.assertEqual(count, 1)
        self.assertEqual(documents.upserted_documents[0]["_id"], f"{prefix}00001")
        self.assertEqual(documents.upserted_documents[0]["chunk_text"], "Updated text.")
        self.assertEqual(documents.deleted_ids, [f"{prefix}00008"])
        self.assertEqual(documents.list_calls[0][0], "documents")
        self.assertEqual(documents.delete_namespaces, ["documents"])

    def test_partial_upsert_does_not_delete_previous_chunks(self):
        prefix = rag.source_prefix("guide.txt")
        documents = FakeDocuments(
            existing_ids=[f"{prefix}00008"],
            upsert_result=FailedBatchResult(),
        )
        index = SimpleNamespace(documents=documents)
        text = ("A useful sentence. " * 100).encode()

        with self.assertRaises(rag.DocumentIndexingError):
            rag.index_document(index, "documents", "guide.txt", text)
        self.assertEqual(documents.deleted_ids, [])

    def test_reports_if_obsolete_chunk_deletion_fails(self):
        prefix = rag.source_prefix("guide.txt")
        documents = FakeDocuments(
            existing_ids=[f"{prefix}00008"],
            delete_error=PineconeError("mocked delete failure"),
        )
        index = SimpleNamespace(documents=documents)

        with self.assertRaisesRegex(rag.DocumentIndexingError, "obsolete chunks"):
            rag.index_document(index, "documents", "guide.txt", b"Updated text.")

    def test_retrieval_uses_integrated_embedding_and_returns_sources(self):
        match = FakeMatch(
            chunk_text="Pinecone stores searchable documents.",
            source_name="guide.pdf",
            chunk_index=3,
        )
        response = SimpleNamespace(matches=[match])
        documents = SimpleNamespace(search=Mock(return_value=response))
        index = SimpleNamespace(documents=documents)

        chunks = rag.retrieve_document_chunks(index, "How are docs stored?", "documents")

        self.assertEqual(chunks[0].source_name, "guide.pdf")
        self.assertEqual(chunks[0].chunk_index, 3)
        self.assertIsInstance(documents.search.call_args.kwargs["score_by"][0], EmbedQuery)
        self.assertEqual(documents.search.call_args.kwargs["namespace"], "documents")

    def test_rag_messages_include_question_sources_and_grounding_instructions(self):
        chunk = rag.RetrievedChunk("guide.pdf", 2, "Relevant text.")

        messages = rag.build_rag_messages("What does it say?", [chunk])

        self.assertIn("only the document excerpts", messages[0]["content"])
        self.assertIn("[guide.pdf, chunk 2]", messages[-1]["content"])
        self.assertIn("What does it say?", messages[-1]["content"])


if __name__ == "__main__":
    unittest.main()
