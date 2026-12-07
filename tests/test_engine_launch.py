"""Tests for engine resolution and command construction.

`ModelProcess._build_cmd` / `_resolve_engine` decide how every model gets
launched. They are pure (no spawning), so the whole matrix of engine types,
named engines and param validation can be covered without subprocesses.
"""

import unittest

import llm


def make_mp(config=None, models=None):
    base = {"llama-server": "llama-server", "llama-params": [], "engines": {}}
    base.update(config or {})
    return llm.ModelProcess(base, models or [])


def _windows(cmd):
    """Yield consecutive pairs of `cmd` so tests can assert on flag+value."""
    for i in range(len(cmd) - 1):
        yield cmd[i], cmd[i + 1]


class FindModelTests(unittest.TestCase):
    def test_find_model_by_name(self):
        mp = make_mp(models=[{"name": "a", "path": "/a.gguf"}])
        self.assertEqual(mp.find_model("a")["path"], "/a.gguf")

    def test_unknown_model_returns_none(self):
        mp = make_mp(models=[])
        self.assertIsNone(mp.find_model("nope"))


class LlamaCppCommandTests(unittest.TestCase):
    def test_default_command_shape(self):
        mp = make_mp()
        model = {"name": "m", "path": "/models/m.gguf"}
        cmd, engine_type = mp._build_cmd(model, 12345)
        self.assertEqual(
            cmd,
            ["llama-server", "-m", "/models/m.gguf", "--host", "127.0.0.1", "--port", "12345"],
        )
        self.assertEqual(engine_type, "llamacpp")

    def test_llama_params_come_before_model_args(self):
        mp = make_mp(config={"llama-params": ["serve"]})
        cmd, _ = mp._build_cmd({"name": "m", "path": "/m.gguf"}, 1)
        self.assertEqual(cmd[:2], ["llama-server", "serve"])
        self.assertEqual(cmd[2:5], ["-m", "/m.gguf", "--host"])

    def test_model_params_translation(self):
        mp = make_mp()
        model = {
            "name": "m",
            "path": "/m.gguf",
            "params": {
                "ctx-size": 4096,
                "n-gpu-layers": -1,
                "--flash-attn": "on",
                "temp": 0.2,
                "no-thing": True,
                "disabled-thing": False,
            },
        }
        cmd, _ = mp._build_cmd(model, 1)
        # Bare keys gain "--", dashed keys are kept as-is, values are stringified.
        for expected in (
            ("--ctx-size", "4096"),
            ("--n-gpu-layers", "-1"),
            ("--flash-attn", "on"),
            ("--temp", "0.2"),
        ):
            self.assertIn(expected, list(_windows(cmd)), f"missing {expected} in {cmd}")
        self.assertIn("--no-thing", cmd)  # bool True -> bare flag
        self.assertNotIn("--disabled-thing", cmd)
        # Params are appended after the fixed flags, never before -m.
        self.assertLess(cmd.index("-m"), cmd.index("--ctx-size"))

    def test_bool_false_param_is_dropped(self):
        mp = make_mp()
        cmd, _ = mp._build_cmd({"name": "m", "path": "/m", "params": {"x": False}}, 1)
        self.assertNotIn("--x", cmd)


class BasaltCommandTests(unittest.TestCase):
    def setUp(self):
        self.config = {"engines": {"b": {"server": "basalt", "type": "basalt"}}}
        self.model = {
            "name": "pack",
            "path": "/models/p.basalt",
            "engine": "b",
            "params": {"temp": 0.5},
        }

    def test_command_shape(self):
        mp = make_mp(config=self.config)
        cmd, engine_type = mp._build_cmd(self.model, 999)
        self.assertEqual(
            cmd,
            [
                "basalt", "serve",
                "--model", "/models/p.basalt",
                "--alias", "pack",
                "--host", "127.0.0.1",
                "--port", "999",
                "--temp", "0.5",
            ],
        )
        self.assertEqual(engine_type, "basalt")

    def test_managed_model_param_is_rejected(self):
        mp = make_mp(config=self.config)
        bad = dict(self.model, params={"port": 1})
        with self.assertRaises(ValueError):
            mp._build_cmd(bad, 999)

    def test_managed_dashed_param_is_rejected(self):
        mp = make_mp(config=self.config)
        bad = dict(self.model, params={"-alias": "x"})
        with self.assertRaises(ValueError):
            mp._build_cmd(bad, 999)

    def test_engine_params_cannot_override_host(self):
        config = {"engines": {"b": {"server": "basalt", "type": "basalt", "params": ["--host", "0.0.0.0"]}}}
        mp = make_mp(config=config)
        with self.assertRaises(ValueError):
            mp._build_cmd(self.model, 999)


class StrataCommandTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "engines": {
                "s": {"server": "strata", "type": "strata", "params": ["--profile", "myprof"]}
            }
        }
        self.model = {"name": "x", "engine": "s", "params": {"temp": 0.3}}

    def test_command_shape(self):
        mp = make_mp(config=self.config)
        cmd, engine_type = mp._build_cmd(self.model, 777)
        self.assertEqual(
            cmd,
            [
                "strata", "serve",
                "--profile", "myprof",
                "--host", "127.0.0.1",
                "--port", "777",
                "--temp", "0.3",
            ],
        )
        self.assertEqual(engine_type, "strata")

    def test_engine_must_select_a_model(self):
        config = {"engines": {"s": {"server": "strata", "type": "strata", "params": []}}}
        mp = make_mp(config=config)
        with self.assertRaises(ValueError):
            mp._build_cmd(self.model, 1)

    def test_engine_params_cannot_set_host(self):
        config = {
            "engines": {
                "s": {"server": "strata", "type": "strata", "params": ["--profile", "p", "--host", "0.0.0.0"]}
            }
        }
        mp = make_mp(config=config)
        with self.assertRaises(ValueError):
            mp._build_cmd(self.model, 1)

    def test_model_params_carry_profile(self):
        # profile/config belong to the engine params, not the model params.
        mp = make_mp(config=self.config)
        bad = dict(self.model, params={"profile": "p"})
        with self.assertRaises(ValueError):
            mp._build_cmd(bad, 1)

    def test_config_selection_is_accepted(self):
        config = {"engines": {"s": {"server": "strata", "type": "strata", "params": ["--config", "/c.yaml"]}}}
        mp = make_mp(config=config)
        cmd, _ = mp._build_cmd(self.model, 1)
        self.assertIn("--config", cmd)
        self.assertIn("/c.yaml", cmd)


class ResolveEngineTests(unittest.TestCase):
    def test_default_engine(self):
        mp = make_mp(config={"llama-params": ["serve"]})
        binary, params, engine_type = mp._resolve_engine({"name": "m"})
        self.assertEqual(binary, "llama-server")
        self.assertEqual(params, ["serve"])
        self.assertEqual(engine_type, "llamacpp")

    def test_named_engine_defaults_to_llamacpp(self):
        config = {"engines": {"e": {"server": "llama-server.exe"}}}
        mp = make_mp(config=config)
        binary, params, engine_type = mp._resolve_engine({"name": "m", "engine": "e"})
        self.assertEqual(binary, "llama-server.exe")
        self.assertEqual(params, [])
        self.assertEqual(engine_type, "llamacpp")

    def test_type_aliases(self):
        for alias in ("llama.cpp", "llama-cpp", "LLAMACPP"):
            config = {"engines": {"e": {"server": "s", "type": alias}}}
            mp = make_mp(config=config)
            _, _, engine_type = mp._resolve_engine({"name": "m", "engine": "e"})
            self.assertEqual(engine_type, "llamacpp", f"alias {alias!r}")

    def test_unknown_engine_name(self):
        mp = make_mp()
        with self.assertRaises(ValueError):
            mp._resolve_engine({"name": "m", "engine": "ghost"})

    def test_empty_engine_name(self):
        mp = make_mp()
        with self.assertRaises(ValueError):
            mp._resolve_engine({"name": "m", "engine": ""})

    def test_engine_must_be_an_object(self):
        config = {"engines": {"e": "llama-server"}}
        mp = make_mp(config=config)
        with self.assertRaises(ValueError):
            mp._resolve_engine({"name": "m", "engine": "e"})

    def test_engine_must_define_server(self):
        config = {"engines": {"e": {"type": "llamacpp"}}}
        mp = make_mp(config=config)
        with self.assertRaises(ValueError):
            mp._resolve_engine({"name": "m", "engine": "e"})

    def test_unknown_engine_type(self):
        config = {"engines": {"e": {"server": "s", "type": "vllm"}}}
        mp = make_mp(config=config)
        with self.assertRaises(ValueError):
            mp._resolve_engine({"name": "m", "engine": "e"})

    def test_engines_must_be_an_object(self):
        mp = make_mp(config={"engines": ["a", "b"]})
        with self.assertRaises(ValueError):
            mp._resolve_engine({"name": "m", "engine": "e"})

    def test_engine_params_must_be_strings(self):
        config = {"engines": {"e": {"server": "s", "params": [1, 2]}}}
        mp = make_mp(config=config)
        with self.assertRaises(ValueError):
            mp._resolve_engine({"name": "m", "engine": "e"})

    def test_default_llama_params_must_be_strings(self):
        mp = make_mp(config={"llama-params": "serve"})
        with self.assertRaises(ValueError):
            mp._resolve_engine({"name": "m"})


if __name__ == "__main__":
    unittest.main()
