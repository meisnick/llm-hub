"""Unit tests for hubconfig context inference and router /v1/models cards."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "hub"))
import hubconfig  # noqa: E402
import llm_router  # noqa: E402


class ContextLengthTests(unittest.TestCase):
    def test_explicit_context_length_wins(self):
        m = {"context_length": 524288, "command": ["llama-server", "-c", "131072"]}
        self.assertEqual(hubconfig.infer_context_length(m), 524288)

    def test_infer_from_cli_flags(self):
        self.assertEqual(
            hubconfig.infer_context_length({"command": ["llama-server", "-c", "262144"]}),
            262144,
        )
        self.assertEqual(
            hubconfig.infer_context_length({"command": ["llama-server", "--ctx-size=131072"]}),
            131072,
        )
        self.assertEqual(
            hubconfig.infer_context_length({"command": ["tensorfold", "serve", "x", "--context", "65536"]}),
            65536,
        )
        self.assertEqual(
            hubconfig.infer_context_length({"command": ["inferrax", "serve", "x", "--max-model-len", "131072"]}),
            131072,
        )

    def test_missing_returns_none(self):
        self.assertIsNone(hubconfig.infer_context_length({"command": ["omlx", "serve"]}))

    def test_model_card_includes_context_length(self):
        card = llm_router._model_card({"id": "Qwen4-35B-A3B", "context_length": 524288})
        self.assertEqual(card["id"], "Qwen4-35B-A3B")
        self.assertEqual(card["context_length"], 524288)
        self.assertEqual(card["max_model_len"], 524288)

    def test_model_card_omits_when_none(self):
        card = llm_router._model_card({"id": "Foo", "context_length": None})
        self.assertNotIn("context_length", card)
        self.assertNotIn("max_model_len", card)


if __name__ == "__main__":
    unittest.main()
