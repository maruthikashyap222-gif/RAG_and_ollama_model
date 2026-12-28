import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import ollama
import rag
from streamlit.testing.v1 import AppTest


class MockOllamaClient:
    def __init__(self, host):
        self.host = host

    def chat(self, *, model, messages):
        self.model = model
        self.messages = messages
        return SimpleNamespace(
            message=SimpleNamespace(
                content="The guide explains it. [guide.txt, chunk 1]"
            )
        )


class AppTests(unittest.TestCase):
    def test_document_chat_displays_answer_and_cited_source(self):
        chunk = rag.RetrievedChunk(
            source_name="guide.txt",
            chunk_index=1,
            text="The guide explains it.",
            score=0.9,
        )
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        with (
            patch.dict(os.environ, {"PINECONE_API_KEY": "test-key"}),
            patch.object(rag, "connect_pinecone", return_value=object()),
            patch.object(rag, "retrieve_document_chunks", return_value=[chunk]),
            patch.object(ollama, "Client", MockOllamaClient),
        ):
            app = AppTest.from_file(str(app_path)).run()
            app.chat_input[0].set_value("What does the guide say?").run()

        self.assertFalse(app.exception)
        rendered_markdown = [item.value for item in app.markdown]
        self.assertTrue(
            any("The guide explains it." in value for value in rendered_markdown)
        )
        self.assertTrue(
            any("guide.txt" in value and "chunk 1" in value for value in rendered_markdown)
        )


if __name__ == "__main__":
    unittest.main()
