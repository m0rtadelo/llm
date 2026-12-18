"""Tests for the optional per-model metadata reported by /api/show.

`thinking` mirrors Ollama's standard {"values": [...], "default": "..."}
object; `max_tokens` is exposed as the Modelfile "num_predict" parameter;
`thinking_control` tells the proxy how the engine consumes reasoning_effort.
All are declared in models.json, validated by the /config API, and passed
through /api/show so clients can configure a model without local overrides.
"""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import llm

THINKING = {"values": ["off", "low", "medium", "high"], "default": "medium"}


class JsonRequest:
    def __init__(self, body):
        self.body = body

    async def json(self):
        return self.body


def _make_server(models):
    return llm.Server({"llama-server": "llama-server", "engines": {}}, models)


def _show(model):
    async def run():
        server = _make_server([model])
        return await server.handle_api_show(JsonRequest({"model": model["name"]}))

    return json.loads(asyncio.run(run()).text)


class ApiShowMetadataTests(unittest.TestCase):
    def test_show_passes_through_thinking_and_num_predict(self):
        model = {
            "name": "m",
            "path": "/m.gguf",
            "context_length": 8192,
            "thinking": THINKING,
            "max_tokens": 4096,
        }

        payload = _show(model)

        self.assertEqual(payload["thinking"], THINKING)
        self.assertEqual(payload["parameters"], "num_ctx 8192\nnum_predict 4096")
        self.assertEqual(payload["model_info"]["llama.context_length"], 8192)

    def test_show_omits_metadata_when_absent(self):
        payload = _show({"name": "m", "path": "/m.gguf"})

        self.assertNotIn("thinking", payload)
        self.assertNotIn("thinking_control", payload)
        self.assertEqual(payload["parameters"], "num_ctx 4096")

    def test_show_ignores_malformed_thinking_from_hand_edited_config(self):
        # /api/show must not crash on a hand-edited models.json; malformed
        # values are simply not forwarded.
        for bad in ("oops", {"values": []}, {"values": "low"}, 42):
            with self.subTest(thinking=bad):
                payload = _show({"name": "m", "path": "/m.gguf", "thinking": bad})
                self.assertNotIn("thinking", payload)

    def test_show_passes_through_thinking_control(self):
        payload = _show({"name": "m", "path": "/m.gguf", "thinking_control": "chat-template"})

        self.assertEqual(payload["thinking_control"], "chat-template")

    def test_show_ignores_invalid_thinking_control_from_hand_edited_config(self):
        for bad in ("vibes", 1, ["chat-template"]):
            with self.subTest(thinking_control=bad):
                payload = _show({"name": "m", "path": "/m.gguf", "thinking_control": bad})
                self.assertNotIn("thinking_control", payload)

    def test_show_ignores_invalid_max_tokens_from_hand_edited_config(self):
        for bad in (0, -1, 1.5, "4096", True):
            with self.subTest(max_tokens=bad):
                payload = _show({"name": "m", "path": "/m.gguf", "max_tokens": bad})
                self.assertNotIn("num_predict", payload["parameters"])


class ConfigValidationMetadataTests(unittest.TestCase):
    def _post(self, models):
        """Run handle_config_api_post against a temp CONFIG_DIR and return (status, payload, saved)."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config_dir = Path(temp_dir)
            (config_dir / "config.json").write_text(
                json.dumps({"port": 11434}), encoding="utf-8"
            )
            with patch.object(llm, "CONFIG_DIR", config_dir):
                async def post():
                    server = llm.Server({"llama-server": "llama-server"}, [])
                    return await server.handle_config_api_post(
                        JsonRequest({"models": models, "engines": {}})
                    )

                response = asyncio.run(post())
            saved = None
            models_path = config_dir / "models.json"
            if models_path.exists():
                saved = json.loads(models_path.read_text(encoding="utf-8"))
        return response.status, json.loads(response.text), saved

    def test_valid_metadata_is_accepted_and_persisted(self):
        models = [{"name": "m", "path": "/m.gguf", "thinking": THINKING, "max_tokens": 4096}]

        status, payload, saved = self._post(models)

        self.assertEqual(status, 200)
        self.assertEqual(saved[0]["thinking"], THINKING)
        self.assertEqual(saved[0]["max_tokens"], 4096)

    def test_thinking_must_be_an_object(self):
        models = [{"name": "m", "path": "/m.gguf", "thinking": ["low"]}]

        status, payload, saved = self._post(models)

        self.assertEqual(status, 400)
        self.assertIn('"thinking" must be a JSON object', payload["error"])
        self.assertIsNone(saved)

    def test_thinking_unknown_field_is_rejected(self):
        models = [{"name": "m", "path": "/m.gguf", "thinking": {"values": ["low"], "defult": "low"}}]

        status, payload, _ = self._post(models)

        self.assertEqual(status, 400)
        self.assertIn("unknown field", payload["error"])

    def test_thinking_values_must_be_a_non_empty_string_array(self):
        cases = [[], "low", [], ["", "low"], ["low", "low"], [3]]
        for values in cases:
            with self.subTest(values=values):
                models = [{"name": "m", "path": "/m.gguf", "thinking": {"values": values}}]
                status, payload, _ = self._post(models)
                self.assertEqual(status, 400)
                self.assertIn("thinking.values", payload["error"])

    def test_thinking_default_must_be_one_of_values(self):
        cases = [{"values": ["low"], "default": "high"}, {"values": ["low"], "default": 3}]
        for thinking in cases:
            with self.subTest(thinking=thinking):
                models = [{"name": "m", "path": "/m.gguf", "thinking": thinking}]
                status, payload, _ = self._post(models)
                self.assertEqual(status, 400)
                self.assertIn("thinking.default", payload["error"])

    def test_invalid_max_tokens_is_rejected(self):
        for bad in (0, -1, 1.5, "4096", True):
            with self.subTest(max_tokens=bad):
                models = [{"name": "m", "path": "/m.gguf", "max_tokens": bad}]
                status, payload, _ = self._post(models)
                self.assertEqual(status, 400)
                self.assertIn("max_tokens", payload["error"])

    def test_valid_thinking_control_is_accepted(self):
        models = [{"name": "m", "path": "/m.gguf", "thinking_control": "chat-template"}]

        status, _, saved = self._post(models)

        self.assertEqual(status, 200)
        self.assertEqual(saved[0]["thinking_control"], "chat-template")

    def test_invalid_thinking_control_is_rejected(self):
        for bad in ("vibes", 1, ["chat-template"]):
            with self.subTest(thinking_control=bad):
                models = [{"name": "m", "path": "/m.gguf", "thinking_control": bad}]
                status, payload, _ = self._post(models)
                self.assertEqual(status, 400)
                self.assertIn("thinking_control", payload["error"])


if __name__ == "__main__":
    unittest.main()