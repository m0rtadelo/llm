"""Tests for the web configuration editor."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import llm


class JsonRequest:
    def __init__(self, body):
        self.body = body

    async def json(self):
        return self.body


class ConfigUiTests(unittest.TestCase):
    def test_root_page_links_to_monitor_and_config(self):
        async def render():
            return await llm.Server({}, []).handle_root(None)

        response = asyncio.run(render())

        self.assertEqual(response.status, 200)
        self.assertIn('href="/monitor"', response.text)
        self.assertIn('href="/config"', response.text)

    def test_config_api_reads_only_models_and_engine_definitions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_dir = Path(temp_dir)
            models = [{"name": "m", "path": "/m.gguf"}]
            engines = {"local": {"server": "engine", "type": "basalt"}}
            (config_dir / "models.json").write_text(
                json.dumps(models), encoding="utf-8"
            )
            (config_dir / "config.json").write_text(
                json.dumps({"port": 11434, "engines": engines}),
                encoding="utf-8",
            )

            with patch.object(llm, "CONFIG_DIR", config_dir):
                async def read():
                    server = llm.Server({}, [])
                    return await server.handle_config_api_get(None)

                response = asyncio.run(read())

        self.assertEqual(response.status, 200)
        self.assertEqual(
            json.loads(response.text),
            {"models": models, "engines": engines},
        )

    def test_apply_stops_engine_and_preserves_other_config(self):
        config = {
            "llama-server": "llama-server",
            "llama-params": [],
            "port": 11434,
            "engines": {"old": {"server": "old-engine"}},
        }
        models = [{"name": "new-model", "path": "/models/new.gguf"}]
        with tempfile.TemporaryDirectory() as temp_dir:
            config_dir = Path(temp_dir)
            (config_dir / "config.json").write_text(
                json.dumps({"port": 1234, "custom_setting": True, "engines": {}}),
                encoding="utf-8",
            )

            with patch.object(llm, "CONFIG_DIR", config_dir):
                async def apply():
                    server = llm.Server(config, [])
                    server.mp.stop = AsyncMock()
                    response = await server.handle_config_api_post(
                        JsonRequest({"models": models, "engines": {}})
                    )
                    return server, response

                server, response = asyncio.run(apply())

            saved_config = json.loads(
                (config_dir / "config.json").read_text(encoding="utf-8")
            )
            saved_models = json.loads(
                (config_dir / "models.json").read_text(encoding="utf-8")
            )

        self.assertEqual(response.status, 200)
        self.assertEqual(saved_config["port"], 1234)
        self.assertTrue(saved_config["custom_setting"])
        self.assertEqual(saved_config["engines"], {})
        self.assertEqual(saved_models, models)
        self.assertEqual(server.models, models)
        self.assertEqual(server.mp.find_model("new-model"), models[0])
        server.mp.stop.assert_awaited_once()

    def test_invalid_configuration_does_not_stop_or_apply(self):
        async def apply_invalid():
            server = llm.Server(
                {"llama-server": "llama-server", "llama-params": [], "engines": {}},
                [{"name": "old", "path": "/old.gguf"}],
            )
            server.mp.stop = AsyncMock()
            request = JsonRequest(
                {
                    "models": [{"name": "broken", "engine": "missing"}],
                    "engines": {},
                }
            )
            response = await server.handle_config_api_post(request)
            return server, response

        server, response = asyncio.run(apply_invalid())

        self.assertEqual(response.status, 400)
        self.assertIn("unknown engine", response.text)
        self.assertEqual(server.models[0]["name"], "old")
        server.mp.stop.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
