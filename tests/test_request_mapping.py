"""Tests for the Ollama -> OpenAI request mapping.

Covers `_add_ollama_controls` (think / chat_template_kwargs / options
forwarding), `_normalize_thinking_control` (per-model reasoning_effort wire
format) and the small helpers used by the request handlers.
"""

import socket
import unittest

import llm


class ChatBodyMappingTests(unittest.TestCase):
    def test_basic_mapping(self):
        body = {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        }
        out = llm.ollama_chat_body_to_openai(body)
        self.assertEqual(
            out,
            {
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            },
        )

    def test_stream_defaults_to_false(self):
        out = llm.ollama_chat_body_to_openai({"model": "m"})
        self.assertFalse(out["stream"])
        self.assertEqual(out["messages"], [])


class OllamaControlsTests(unittest.TestCase):
    def test_think_false_disables_thinking(self):
        out = {}
        llm._add_ollama_controls({"think": False}, out)
        self.assertEqual(out["chat_template_kwargs"], {"enable_thinking": False})
        self.assertNotIn("reasoning_effort", out)

    def test_think_string_off_levels(self):
        for level in ("off", "none", "false", "", "Off", " disabled "):
            out = {}
            llm._add_ollama_controls({"think": level}, out)
            self.assertEqual(
                out.get("chat_template_kwargs"),
                {"enable_thinking": False},
                f"think={level!r} should disable thinking",
            )
            self.assertNotIn("reasoning_effort", out)

    def test_think_effort_level_sets_reasoning_effort(self):
        for level in ("low", "medium", "high"):
            out = {}
            llm._add_ollama_controls({"think": level}, out)
            self.assertEqual(out["reasoning_effort"], level, f"think={level!r}")
            self.assertNotIn("chat_template_kwargs", out)

    def test_think_on_levels_add_nothing(self):
        for level in ("true", "on", True):
            out = {}
            llm._add_ollama_controls({"think": level}, out)
            self.assertEqual(out, {}, f"think={level!r} should add nothing")

    def test_chat_template_kwargs_passthrough(self):
        body = {"chat_template_kwargs": {"foo": "bar"}}
        out = {}
        llm._add_ollama_controls(body, out)
        self.assertEqual(out["chat_template_kwargs"], {"foo": "bar"})

    def test_think_merges_into_existing_template_kwargs(self):
        body = {"chat_template_kwargs": {"enable_thinking": True}, "think": False}
        out = {}
        llm._add_ollama_controls(body, out)
        self.assertEqual(out["chat_template_kwargs"], {"enable_thinking": False})

    def test_input_body_is_not_mutated(self):
        body = {"chat_template_kwargs": {"enable_thinking": True}, "think": False}
        snapshot = {"chat_template_kwargs": {"enable_thinking": True}, "think": False}
        llm._add_ollama_controls(body, {})
        self.assertEqual(body, snapshot)

    def test_options_are_mapped(self):
        body = {
            "options": {
                "temperature": 0.5,
                "top_p": 0.9,
                "top_k": 40,
                "min_p": 0.05,
                "seed": 123,
                "stop": ["END"],
            }
        }
        out = {}
        llm._add_ollama_controls(body, out)
        self.assertEqual(out["temperature"], 0.5)
        self.assertEqual(out["top_p"], 0.9)
        self.assertEqual(out["top_k"], 40)
        self.assertEqual(out["min_p"], 0.05)
        self.assertEqual(out["seed"], 123)
        self.assertEqual(out["stop"], ["END"])

    def test_engine_only_options_are_skipped(self):
        body = {"options": {"num_ctx": 4096, "n_gpu_layers": 99}}
        out = {}
        llm._add_ollama_controls(body, out)
        self.assertNotIn("num_ctx", out)
        self.assertNotIn("n_gpu_layers", out)
        self.assertNotIn("chat_template_kwargs", out)

    def test_num_predict_becomes_max_tokens(self):
        out = {}
        llm._add_ollama_controls({"options": {"num_predict": 128}}, out)
        self.assertEqual(out["max_tokens"], 128)

    def test_non_positive_num_predict_ignored(self):
        for value in (0, -1):
            out = {}
            llm._add_ollama_controls({"options": {"num_predict": value}}, out)
            self.assertNotIn("max_tokens", out)

    def test_options_not_a_dict_is_ignored(self):
        out = {}
        llm._add_ollama_controls({"options": "temperature=0.5"}, out)
        self.assertEqual(out, {})

    def test_full_body_mapping(self):
        body = {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "think": False,
            "options": {"temperature": 0.2, "num_predict": 64},
        }
        out = llm.ollama_chat_body_to_openai(body)
        self.assertEqual(out["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(out["temperature"], 0.2)
        self.assertEqual(out["max_tokens"], 64)
        self.assertTrue(out["stream"])


class ThinkingControlTests(unittest.TestCase):
    """Tests for `_normalize_thinking_control` (standard reasoning_effort -> engine wire format)."""

    def test_no_control_mode_is_passthrough(self):
        body = {"reasoning_effort": "high"}
        out = llm._normalize_thinking_control({"name": "m"}, body)
        self.assertEqual(out, {"reasoning_effort": "high"})

    def test_missing_model_is_passthrough(self):
        body = {"reasoning_effort": "high"}
        out = llm._normalize_thinking_control(None, body)
        self.assertEqual(out, {"reasoning_effort": "high"})

    def test_unknown_control_mode_is_passthrough(self):
        body = {"reasoning_effort": "high"}
        out = llm._normalize_thinking_control({"thinking_control": "vibes"}, body)
        self.assertEqual(out, {"reasoning_effort": "high"})

    def test_off_level_disables_thinking(self):
        for level in ("off", "Off", "none", "false", ""):
            with self.subTest(level=level):
                body = {"reasoning_effort": level}
                out = llm._normalize_thinking_control(
                    {"thinking_control": "chat-template"}, body
                )
                self.assertEqual(
                    out["chat_template_kwargs"], {"enable_thinking": False}
                )
                self.assertNotIn("reasoning_effort", out)

    def test_effort_level_sets_enabled_and_effort(self):
        body = {"reasoning_effort": "High"}
        out = llm._normalize_thinking_control(
            {"thinking_control": "chat-template"}, body
        )
        self.assertEqual(
            out["chat_template_kwargs"],
            {"enable_thinking": True, "reasoning_effort": "high"},
        )

    def test_no_reasoning_effort_is_noop(self):
        body = {"messages": []}
        out = llm._normalize_thinking_control(
            {"thinking_control": "chat-template"}, body
        )
        self.assertNotIn("chat_template_kwargs", out)

    def test_merges_into_existing_chat_template_kwargs(self):
        body = {
            "reasoning_effort": "high",
            "chat_template_kwargs": {"preserve_thinking": True},
        }
        out = llm._normalize_thinking_control(
            {"thinking_control": "chat-template"}, body
        )
        self.assertEqual(
            out["chat_template_kwargs"],
            {
                "preserve_thinking": True,
                "enable_thinking": True,
                "reasoning_effort": "high",
            },
        )


class HelperTests(unittest.TestCase):
    def test_model_map_from_list(self):
        models = [{"name": "a"}, {"name": "b"}]
        self.assertEqual(llm.model_map_from_list(models), {"a": {"name": "a"}, "b": {"name": "b"}})

    def test_model_map_from_list_duplicates_last_wins(self):
        models = [{"name": "a", "v": 1}, {"name": "a", "v": 2}]
        self.assertEqual(llm.model_map_from_list(models)["a"]["v"], 2)

    def test_model_map_empty(self):
        self.assertEqual(llm.model_map_from_list([]), {})

    def test_find_free_port_is_bindable(self):
        port = llm.find_free_port()
        self.assertIsInstance(port, int)
        self.assertGreater(port, 0)
        # The port should actually be bindable right after being reported free.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("", port))


if __name__ == "__main__":
    unittest.main()
