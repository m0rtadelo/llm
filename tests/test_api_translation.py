"""Tests for the OpenAI -> Ollama response translation layer.

These pure functions are what Ollama clients (ollamaChat, Continue, ...)
actually see, and they are the most fragile part of the proxy: engine
response shapes vary between streaming/non-streaming and between usage/timings.
"""

import unittest

import llm


class UpstreamTimingTests(unittest.TestCase):
    def test_usage_only(self):
        out = llm._upstream_timing(
            {"usage": {"prompt_tokens": 10, "completion_tokens": 20}}
        )
        self.assertEqual(out["prompt_eval_count"], 10)
        self.assertEqual(out["eval_count"], 20)
        self.assertEqual(out["prompt_eval_duration"], 0)
        self.assertEqual(out["eval_duration"], 0)
        self.assertEqual(out["total_duration"], 0)

    def test_timings_only_converts_ms_to_ns(self):
        out = llm._upstream_timing(
            {
                "timings": {
                    "prompt_n": 5,
                    "predicted_n": 7,
                    "prompt_ms": 100.0,
                    "predicted_ms": 200.5,
                }
            }
        )
        self.assertEqual(out["prompt_eval_count"], 5)
        self.assertEqual(out["eval_count"], 7)
        self.assertEqual(out["prompt_eval_duration"], 100_000_000)
        self.assertEqual(out["eval_duration"], 200_500_000)
        self.assertEqual(out["total_duration"], 300_500_000)

    def test_usage_takes_precedence_over_timings(self):
        out = llm._upstream_timing(
            {
                "usage": {"prompt_tokens": 1, "completion_tokens": 2},
                "timings": {"prompt_n": 9, "predicted_n": 9},
            }
        )
        self.assertEqual(out["prompt_eval_count"], 1)
        self.assertEqual(out["eval_count"], 2)

    def test_zero_usage_falls_back_to_timings(self):
        # `or` semantics: a falsy 0 prompt_tokens must fall through to timings.
        out = llm._upstream_timing(
            {
                "usage": {"prompt_tokens": 0, "completion_tokens": 3},
                "timings": {"prompt_n": 42, "predicted_n": 3},
            }
        )
        self.assertEqual(out["prompt_eval_count"], 42)
        self.assertEqual(out["eval_count"], 3)

    def test_empty_response_yields_zeros(self):
        out = llm._upstream_timing({})
        self.assertEqual(
            out,
            {
                "prompt_eval_count": 0,
                "eval_count": 0,
                "prompt_eval_duration": 0,
                "eval_duration": 0,
                "total_duration": 0,
            },
        )

    def test_partial_timings(self):
        out = llm._upstream_timing({"timings": {"prompt_ms": 50.0}})
        self.assertEqual(out["prompt_eval_count"], 0)
        self.assertEqual(out["total_duration"], 50_000_000)


class ChatChunkTranslationTests(unittest.TestCase):
    def test_content_chunk(self):
        chunk = {"choices": [{"delta": {"content": "hi"}}]}
        out = llm.openai_chunk_to_ollama(chunk)
        self.assertEqual(out, {"message": {"role": "assistant", "content": "hi"}, "done": False})

    def test_reasoning_content_becomes_thinking(self):
        chunk = {"choices": [{"delta": {"reasoning_content": "hm"}}]}
        out = llm.openai_chunk_to_ollama(chunk)
        self.assertEqual(out["message"]["thinking"], "hm")

    def test_reasoning_field_alias(self):
        # Some engines send "reasoning" instead of "reasoning_content".
        chunk = {"choices": [{"delta": {"reasoning": "hm"}}]}
        out = llm.openai_chunk_to_ollama(chunk)
        self.assertEqual(out["message"]["thinking"], "hm")

    def test_finish_chunk_reports_done_and_timing(self):
        chunk = {
            "choices": [{"delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4},
        }
        out = llm.openai_chunk_to_ollama(chunk)
        self.assertTrue(out["done"])
        self.assertEqual(out["done_reason"], "stop")
        self.assertEqual(out["prompt_eval_count"], 3)
        self.assertEqual(out["eval_count"], 4)

    def test_empty_choices_do_not_crash(self):
        out = llm.openai_chunk_to_ollama({"choices": []})
        self.assertEqual(out["message"]["content"], "")
        self.assertFalse(out["done"])


class ChatFullTranslationTests(unittest.TestCase):
    def test_full_response(self):
        # Non-streaming OpenAI responses carry `usage` at the top level.
        data = {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "yo"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4},
        }
        out = llm.openai_full_to_ollama(data, "mymodel")
        self.assertEqual(out["model"], "mymodel")
        self.assertEqual(out["message"], {"role": "assistant", "content": "yo"})
        self.assertTrue(out["done"])
        self.assertEqual(out["done_reason"], "stop")
        self.assertEqual(out["prompt_eval_count"], 3)
        self.assertEqual(out["eval_count"], 4)

    def test_missing_message_defaults(self):
        out = llm.openai_full_to_ollama({"choices": [{}]}, "m")
        self.assertEqual(out["message"]["content"], "")
        self.assertEqual(out["message"]["role"], "assistant")


class GenerateTranslationTests(unittest.TestCase):
    def test_chunk_uses_response_field(self):
        chunk = {"choices": [{"delta": {"content": "part"}}]}
        out = llm.openai_chunk_to_ollama_generate(chunk)
        self.assertEqual(out, {"response": "part", "done": False})

    def test_finish_chunk(self):
        chunk = {"choices": [{"delta": {}, "finish_reason": "length"}]}
        out = llm.openai_chunk_to_ollama_generate(chunk)
        self.assertTrue(out["done"])
        self.assertEqual(out["done_reason"], "length")

    def test_full_response(self):
        data = {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "yo"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2},
        }
        out = llm.openai_full_to_ollama_generate(data, "m")
        self.assertEqual(out["response"], "yo")
        self.assertEqual(out["model"], "m")
        self.assertTrue(out["done"])
        self.assertEqual(out["eval_count"], 2)


if __name__ == "__main__":
    unittest.main()
