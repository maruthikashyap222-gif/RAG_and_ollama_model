import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import HTTPException
from fastapi.testclient import TestClient

import api
import rag


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(api.app)

    def test_health_route_does_not_require_provider_credentials(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"message": "RAG API is running"})

    def test_ask_returns_generated_answer_and_retrieved_sources(self):
        chunk = rag.RetrievedChunk("guide.pdf", 2, "Relevant context.")
        ollama_client = Mock()
        ollama_client.chat.return_value = SimpleNamespace(
            message=SimpleNamespace(content="Grounded answer.")
        )

        with (
            patch.object(api, "get_index", return_value=object()),
            patch.object(api, "get_document_namespace", return_value="documents"),
            patch.object(api, "get_ollama_client", return_value=ollama_client),
            patch.object(rag, "retrieve_document_chunks", return_value=[chunk]),
        ):
            response = self.client.post(
                "/api/ask", json={"question": "What does the guide say?"}
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer"], "Grounded answer.")
        self.assertEqual(
            response.json()["sources"],
            [
                {
                    "source_name": "guide.pdf",
                    "chunk_index": 2,
                    "text": "Relevant context.",
                }
            ],
        )
        chat_messages = ollama_client.chat.call_args.kwargs["messages"]
        self.assertIn("What does the guide say?", chat_messages[-1]["content"])
        self.assertIn("Relevant context.", chat_messages[-1]["content"])
        ollama_client.chat.assert_called_once()

    def test_faq_route_uses_faq_retrieval_and_returns_grounded_answer(self):
        chunk = rag.RetrievedChunk("faq.csv", 1, "FAQ answer context.")
        ollama_client = Mock()
        ollama_client.chat.return_value = SimpleNamespace(
            message=SimpleNamespace(content="FAQ response.")
        )

        with (
            patch.object(api, "get_index", return_value=object()),
            patch.object(api, "get_ollama_client", return_value=ollama_client),
            patch.object(rag, "search_faqs", return_value=[chunk]) as search_faqs,
        ):
            response = self.client.post(
                "/api/faq", json={"question": "What is in the FAQ?"}
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer"], "FAQ response.")
        search_faqs.assert_called_once()

    def test_ask_rejects_blank_question_without_connecting_to_services(self):
        with patch.object(api, "get_index") as get_index:
            response = self.client.post("/api/ask", json={"question": "  "})

        self.assertEqual(response.status_code, 400)
        get_index.assert_not_called()

    def test_ask_returns_configuration_error_when_pinecone_key_is_missing(self):
        with patch.dict(os.environ, {}, clear=True):
            response = self.client.post("/api/ask", json={"question": "A valid question"})

        self.assertEqual(response.status_code, 503)
        self.assertIn("Pinecone is not configured", response.json()["detail"])

    def test_ask_reports_clear_error_when_local_ollama_is_unreachable(self):
        ollama_client = Mock()
        ollama_client.chat.side_effect = ConnectionError("service unavailable")
        chunk = rag.RetrievedChunk("guide.pdf", 1, "Relevant context.")
        with (
            patch.object(api, "get_index", return_value=object()),
            patch.object(api, "get_document_namespace", return_value="documents"),
            patch.object(api, "get_ollama_client", return_value=ollama_client),
            patch.object(rag, "retrieve_document_chunks", return_value=[chunk]),
        ):
            response = self.client.post("/api/ask", json={"question": "Question?"})

        self.assertEqual(response.status_code, 503)
        self.assertIn("Check OLLAMA_HOST", response.json()["detail"])

    def test_upload_forwards_csv_to_existing_indexing_pipeline(self):
        with (
            patch.object(api, "get_index", return_value=object()),
            patch.object(api, "get_document_namespace", return_value="documents"),
            patch.object(rag, "index_document", return_value=3) as index_document,
        ):
            response = self.client.post(
                "/api/upload",
                files={"file": ("faq.csv", b"question,answer\nQ,A\n", "text/csv")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["chunks"], 3)
        self.assertEqual(
            index_document.call_args.args[1:],
            ("documents", "faq.csv", b"question,answer\nQ,A\n"),
        )

    def test_upload_rejects_oversized_file_before_connecting_to_pinecone(self):
        oversized_file = b"x" * (rag.MAX_FILE_SIZE_BYTES + 1)
        with patch.object(api, "get_index") as get_index:
            response = self.client.post(
                "/api/upload",
                files={"file": ("large.csv", oversized_file, "text/csv")},
            )

        self.assertEqual(response.status_code, 413)
        get_index.assert_not_called()

    def test_hosted_ollama_requires_a_backend_api_key(self):
        with patch.dict(
            os.environ,
            {"OLLAMA_HOST": "https://ollama.com"},
            clear=True,
        ):
            with self.assertRaisesRegex(HTTPException, "OLLAMA_API_KEY is required"):
                api.get_ollama_client()

    def test_local_ollama_defaults_to_local_host_without_api_key(self):
        client = Mock()
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(api.ollama, "Client", return_value=client) as ollama_client,
        ):
            result = api.get_ollama_client()
            model = api.get_ollama_model()

        self.assertIs(result, client)
        ollama_client.assert_called_once_with(
            host="http://localhost:11434",
            headers={},
        )
        self.assertEqual(model, "llama3.2")

    def test_hosted_ollama_key_is_sent_only_as_a_server_header(self):
        client = Mock()
        with (
            patch.dict(
                os.environ,
                {
                    "OLLAMA_HOST": "https://ollama.com",
                    "OLLAMA_API_KEY": "test-key",
                },
                clear=True,
            ),
            patch.object(api.ollama, "Client", return_value=client) as ollama_client,
        ):
            result = api.get_ollama_client()

        self.assertIs(result, client)
        ollama_client.assert_called_once_with(
            host="https://ollama.com",
            headers={"Authorization": "Bearer test-key"},
        )

    def test_cors_origins_are_explicit_and_comma_separated(self):
        with patch.dict(
            os.environ,
            {"CORS_ORIGINS": "https://example.netlify.app, https://chat.example.com"},
            clear=True,
        ):
            self.assertEqual(
                api._configured_origins(),
                ["https://example.netlify.app", "https://chat.example.com"],
            )


if __name__ == "__main__":
    unittest.main()
