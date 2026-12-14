"""Offline unit and UI tests requiring no real Gemini API key."""

import os
import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_google_genai.chat_models import (
    GoogleAuthenticationError,
    GoogleModelNotFoundError,
    GoogleRateLimitError,
    GoogleTimeoutError,
)
from streamlit.testing.v1 import AppTest

import app
import rag
from config import BASE_DIR, DEFAULT_PROMPT_VERSION, PROMPTS_DIR
from ingest import make_chunk_id, split_pages

APP_PATH = str(BASE_DIR / "app.py")


class OfflineTests(unittest.TestCase):
    """Test prompts, chunk ID determinism, error formatting, and Streamlit UI offline."""

    def test_versioned_prompts_exist(self) -> None:
        for name in ("router", "relevance", "rewrite", "answer", "decline", "eval_judge"):
            text = rag.load_prompt(name, DEFAULT_PROMPT_VERSION, PROMPTS_DIR)
            self.assertTrue(len(text) > 0, f"Prompt {name} should not be empty")

    def test_split_pages_deterministic_ids(self) -> None:
        pages = [
            Document(
                page_content="First sentence. " * 100,
                metadata={"file_name": "handbook.pdf", "source": "handbook.pdf", "page": 1},
            )
        ]
        chunks_a, ids_a = split_pages(pages)
        chunks_b, ids_b = split_pages(pages)

        self.assertGreater(len(chunks_a), 1)
        self.assertEqual(ids_a, ids_b)
        self.assertEqual(len(ids_a), len(set(ids_a)))
        self.assertEqual(
            ids_a[0],
            make_chunk_id("handbook.pdf", 1, 0, chunks_a[0].page_content),
        )

    def test_format_api_error_messages(self) -> None:
        self.assertIn(
            "authentication failed",
            app.format_api_error(GoogleAuthenticationError("bad key")).lower(),
        )
        self.assertIn(
            "rate limit",
            app.format_api_error(GoogleRateLimitError("429")).lower(),
        )
        self.assertIn(
            "not found",
            app.format_api_error(GoogleModelNotFoundError("404")).lower(),
        )
        self.assertIn(
            "timeout",
            app.format_api_error(GoogleTimeoutError("timeout")).lower(),
        )
        self.assertIn(
            "configuration error",
            app.format_api_error(ValueError("Missing GOOGLE_API_KEY")).lower(),
        )

    def test_streamlit_app_missing_key_and_mocked_chat(self) -> None:
        with patch.dict(os.environ, {"GOOGLE_API_KEY": "", "GEMINI_API_KEY": ""}, clear=False):
            at = AppTest.from_file(APP_PATH).run()
            self.assertFalse(at.exception)
            at.chat_input[0].set_value("When is registration?").run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.error), 1)
            self.assertIn("Missing GOOGLE_API_KEY", at.error[0].value)

        class FakeChain:
            def invoke(self, _question: str) -> dict:
                return {
                    "answer": "Registration opens Sept 1 (calendar.pdf, page 3).",
                    "sources": [{"file_name": "calendar.pdf", "page": 3}],
                    "retry_count": 1,
                    "search_query": "registration dates",
                }

        with patch.object(rag, "create_default_chain", return_value=FakeChain()):
            at2 = AppTest.from_file(APP_PATH).run()
            at2.chat_input[0].set_value("When does registration open?").run()
            self.assertFalse(at2.exception)
            self.assertEqual(len(at2.session_state["messages"]), 2)
            self.assertIn("calendar.pdf", at2.chat_message[1].markdown[0].value)
            self.assertIn("calendar.pdf", at2.chat_message[1].expander[0].markdown[0].value)

            at2.sidebar.button[0].click().run()
            self.assertEqual(len(at2.session_state["messages"]), 0)


if __name__ == "__main__":
    unittest.main()
