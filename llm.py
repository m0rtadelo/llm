#!/usr/bin/env python3
"""llm - Lightweight Ollama-compatible server for llama.cpp.

Usage:
  llm.py serve [--port PORT]
"""

import argparse
import asyncio
import collections
import errno
import html
import json
import logging
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from string import Template

import aiohttp
from aiohttp import web
from aiohttp.client_exceptions import ClientConnectionResetError

logger = logging.getLogger("llm")

CONFIG_DIR = Path.home() / ".config" / "llm"
VERSION = "0.1.0"
DEFAULT_CONFIG = {
    "llama-server": "llama-server",
    "llama-params": [],
    "port": 11434,
    "host": "0.0.0.0",
    "idle_timeout": 600,
    "load_timeout": 300,
    "llama_log_level": "info",
    "engines": {},
    # HTTP request body limit in bytes. The aiohttp default (1 MiB) rejects
    # chat requests carrying images, since base64-encoded images inflate the
    # JSON body beyond that ceiling.
    "max_body_size": 32 * 1024 * 1024,
    # /monitor proxies the engine's own HTML monitor. Read-only by default:
    # POST/PUT/DELETE are refused so the engine UI's Load/Unload/chat cannot
    # fight llm's model lifecycle. Set true to pass every method through.
    "monitor_allow_control": False,
    # When true, a monitor request counts as activity and keeps the model
    # loaded. Off by default so an open tab still respects idle_timeout.
    "monitor_keepalive": False,
    # Processes to kill right before spawning an engine, to free RAM/VRAM
    # (e.g. Steam in Big Picture mode). Names are matched per-platform:
    # "steam" -> taskkill /IM steam.exe on Windows, pkill -x steam elsewhere.
    # Set to [] to disable.
    "kill_processes": ["steam"],
}

# Optional per-model metadata beyond engine params, declared in models.json
# and reported by /api/show using Ollama's standard shapes:
#   "thinking"   -> {"values": [...], "default": "..."} (Ollama's thinking object)
#   "max_tokens" -> exposed as the Modelfile "num_predict" parameter
# "thinking_control" tells the proxy how the engine consumes the client's
# standard OpenAI reasoning_effort:
#   absent        -> pass-through: reasoning_effort goes to the engine as-is
#   "chat-template" -> the proxy synthesizes chat_template_kwargs
#                    {"enable_thinking": <bool>, "reasoning_effort": <level|None>}
#                    from the received reasoning_effort (off/false/none/...
#                    disable thinking; other level names pass through).
THINKING_CONTROL_MODES = ("chat-template",)


def _normalize_thinking_control(model, body):
    """Translate the client's standard OpenAI reasoning_effort into the wire
    format the model's engine expects, mutating `body` in place.

    No-op when the model declares no thinking_control: the client already
    uses the engine's native format. With "chat-template", an incoming
    reasoning_effort becomes chat_template_kwargs {enable_thinking, reasoning_effort}.
    """
    if (model or {}).get("thinking_control") != "chat-template":
        return body
    effort = body.pop("reasoning_effort", None)
    if effort is None:
        return body
    kwargs = dict(body.get("chat_template_kwargs") or {})
    level = str(effort).strip().lower()
    if level in _THINK_OFF_LEVELS:
        kwargs["enable_thinking"] = False
    else:
        kwargs["enable_thinking"] = True
        kwargs["reasoning_effort"] = level
    body["chat_template_kwargs"] = kwargs
    return body

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

# Engine "type" values accepted in config.json. "llamacpp" is the default so
# existing configurations keep working without a "type" key.
_ENGINE_TYPE_ALIASES = {
    "llamacpp": "llamacpp",
    "llama.cpp": "llamacpp",
    "llama-cpp": "llamacpp",
    "basalt": "basalt",
    "strata": "strata",
}

# Options that llm sets itself when it launches Basalt. Letting a model's
# "params" override them would break model names or the proxy's connection.
_BASALT_MANAGED_PARAMS = {
    "model",
    "config",
    "alias",
    "host",
    "port",
    "api-key",
    "api-key-file",
}

# Strata is started with `strata serve`. The profile/config that selects the
# model belongs in the engine's "params"; host and port are set by llm.
# A model's "params" are `strata serve` flags, so they must not repeat these.
_STRATA_RESERVED_PARAMS = {
    "host",
    "port",
    "profile",
    "config",
    "api-key",
    "no-api-key",
}
_STRATA_SELECTION_PARAMS = {"profile", "config"}

# Hop-by-hop headers the /monitor proxy must not copy from the engine.
_HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "content-length",
    "content-encoding", "set-cookie", "date", "server",
}

# Absolute URLs inside an engine's page (href="/web/...", src="/fonts/...")
# must point back into the /monitor/ prefix. Protocol-relative "//host" and
# pure fragments are left alone.
_ABS_URL_RE = re.compile(r'(\b(?:href|src|action)\s*=\s*["\'])/(?![/#])')
_CSS_URL_RE = re.compile(r'(url\(\s*["\']?)/(?![/#])')

# Shown when there is no engine monitor to proxy. Self-contained: it polls
# /_monitor/info and reloads /monitor as soon as a Basalt/Strata model is live.
_MONITOR_PAGE = Template("""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>$title - llm</title>
<style>
:root{color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;min-height:100vh;display:grid;place-items:center;padding:32px;
  font:15px/1.55 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;
  background:#0b0d10;color:#e6e9ee}
.card{max-width:580px;width:100%;background:#12151a;border:1px solid #232833;
  border-radius:16px;padding:28px 30px;box-shadow:0 18px 60px rgba(0,0,0,.45)}
.badge{display:inline-flex;align-items:center;gap:8px;font-size:12px;font-weight:600;
  letter-spacing:.08em;text-transform:uppercase;color:#8b95a7;margin-bottom:14px}
.dot{width:8px;height:8px;border-radius:50%;background:$color;
  box-shadow:0 0 0 4px rgba(255,255,255,.06)}
h1{margin:0 0 10px;font-size:22px;letter-spacing:-.02em}
p{margin:0;color:#a6b0c0}
.meta{margin-top:20px;padding-top:16px;border-top:1px solid #232833;font-size:13px;color:#7d8798}
code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;color:#c9d3e3}
</style>
</head>
<body>
<main class="card">
  <div class="badge"><span class="dot"></span>$badge</div>
  <h1>$title</h1>
  <p>$message</p>
  <div class="meta">$meta</div>
</main>
$script
</body>
</html>
""")

_HOME_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>llm</title>
<style>
:root{color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;min-height:100vh;display:grid;place-items:center;padding:24px;
  font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;
  background:#0b0d10;color:#e6e9ee}
main{width:min(440px,100%);padding:30px;background:#12151a;
  border:1px solid #232833;border-radius:16px}
h1{margin:0 0 8px;font-size:26px}
p{margin:0 0 24px;color:#a6b0c0}
nav{display:grid;gap:12px}
a{padding:13px 16px;border-radius:9px;background:#1a2533;color:#d9e8ff;
  text-decoration:none;font-weight:600}
a:hover{background:#24364b}
</style>
</head>
<body>
<main>
  <h1>llm</h1>
  <p>Local inference server</p>
  <nav aria-label="Main navigation">
    <a href="/monitor">Monitor</a>
    <a href="/config">Configuration</a>
  </nav>
</main>
</body>
</html>
"""

_CONFIG_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Configuration - llm</title>
<style>
:root{color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;padding:24px;background:#0b0d10;color:#e6e9ee;
  font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1900px;margin:auto}
header{display:flex;justify-content:space-between;align-items:center;margin-bottom:20px}
h1{font-size:24px;margin:0}
a{color:#9cc8ff}
.editors{display:grid;grid-template-columns:1fr 1fr;gap:18px}
section{min-width:0}
h2{font-size:16px;margin:0 0 8px}
textarea{width:100%;height:min(62vh,620px);resize:vertical;padding:14px;
  border:1px solid #303846;border-radius:9px;background:#12151a;color:#e6e9ee;
  font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;tab-size:2}
.actions{display:flex;gap:10px;margin-top:16px;align-items:center;flex-wrap:wrap}
button{border:0;border-radius:8px;padding:10px 15px;background:#2d6cdf;
  color:white;font:inherit;font-weight:600;cursor:pointer}
button.secondary{background:#29313d}
button:disabled{opacity:.55;cursor:wait}
#status{color:#a6b0c0}
#status.error{color:#ff8585}
.note{margin:14px 0 0;color:#a6b0c0}
@media(max-width:720px){.editors{grid-template-columns:1fr}textarea{height:42vh}}
</style>
</head>
<body>
<main>
  <header><h1>Configuration</h1><nav><a href="/">Home</a> · <a href="/monitor">Monitor</a></nav></header>
  <div class="editors">
    <section><h2>models.json</h2><textarea id="models" spellcheck="false" aria-label="Models JSON"></textarea></section>
    <section><h2>config.json — engines</h2><textarea id="engines" spellcheck="false" aria-label="Engines JSON"></textarea></section>
  </div>
  <div class="actions">
    <button id="reload" class="secondary" type="button">Reload from disk</button>
    <button id="apply" type="button">Apply changes</button>
    <span id="status" role="status"></span>
  </div>
  <p class="note">Applying changes stops the currently running engine. Other config.json settings are left unchanged.</p>
</main>
<script>
(function(){
  var models=document.getElementById('models');
  var engines=document.getElementById('engines');
  var status=document.getElementById('status');
  var reload=document.getElementById('reload');
  var apply=document.getElementById('apply');
  function show(message,error){
    status.textContent=message;
    status.className=error?'error':'';
  }
  function setBusy(busy){
    reload.disabled=busy;
    apply.disabled=busy;
  }
  async function load(){
    setBusy(true);
    show('Loading configuration…');
    try{
      var response=await fetch('/api/config',{cache:'no-store'});
      var data=await response.json();
      if(!response.ok) throw new Error(data.error||response.statusText);
      models.value=JSON.stringify(data.models,null,2);
      engines.value=JSON.stringify(data.engines,null,2);
      show('Configuration loaded.');
    }catch(error){show(error.message,true);}
    finally{setBusy(false);}
  }
  async function save(){
    var config;
    try{
      config={models:JSON.parse(models.value),engines:JSON.parse(engines.value)};
    }catch(error){show('Invalid JSON: '+error.message,true);return;}
    if(!confirm('Applying changes will stop the active engine. Continue?')) return;
    setBusy(true);
    show('Validating, saving and stopping the active engine…');
    try{
      var response=await fetch('/api/config',{
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body:JSON.stringify(config)
      });
      var data=await response.json();
      if(!response.ok) throw new Error(data.error||response.statusText);
      models.value=JSON.stringify(data.models,null,2);
      engines.value=JSON.stringify(data.engines,null,2);
      show('Configuration applied. The engine is stopped.');
    }catch(error){show(error.message,true);}
    finally{setBusy(false);}
  }
  reload.addEventListener('click',load);
  apply.addEventListener('click',save);
  load();
})();
</script>
</body>
</html>
"""


def _validate_model_metadata(model, label):
    """Validate the optional per-model metadata reported by /api/show.

    `thinking` mirrors Ollama's standard {"values": [...], "default": "..."}
    object (level names are model-defined, as in Ollama). `max_tokens` is a
    positive integer, exposed as the Modelfile "num_predict" parameter.
    Raises ValueError with a message prefixed by `label` on any problem.
    """
    thinking = model.get("thinking")
    if thinking is not None:
        if not isinstance(thinking, dict):
            raise ValueError(f'{label} "thinking" must be a JSON object')
        unknown = sorted(set(thinking) - {"values", "default"})
        if unknown:
            raise ValueError(
                f'{label} "thinking" has unknown field(s): {", ".join(unknown)}'
            )
        values = thinking.get("values")
        if not isinstance(values, list) or not values:
            raise ValueError(f'{label} "thinking.values" must be a non-empty array')
        for value in values:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f'{label} "thinking.values" must contain non-empty strings'
                )
        if len(set(values)) != len(values):
            raise ValueError(f'{label} "thinking.values" must not contain duplicates')
        default = thinking.get("default")
        if default is not None and (
            not isinstance(default, str) or default not in values
        ):
            raise ValueError(
                f'{label} "thinking.default" must be one of "thinking.values"'
            )
    max_tokens = model.get("max_tokens")
    if max_tokens is not None:
        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens <= 0
        ):
            raise ValueError(f'{label} "max_tokens" must be a positive integer')
    thinking_control = model.get("thinking_control")
    if thinking_control is not None and thinking_control not in THINKING_CONTROL_MODES:
        raise ValueError(
            f'{label} "thinking_control" must be one of: {", ".join(THINKING_CONTROL_MODES)}'
        )


def load_config():
    config_path = CONFIG_DIR / "config.json"
    models_path = CONFIG_DIR / "models.json"

    config = dict(DEFAULT_CONFIG)
    if config_path.exists():
        with open(config_path) as f:
            config.update(json.load(f))

    models = []
    if models_path.exists():
        with open(models_path) as f:
            models = json.load(f)

    return config, models


def _read_editable_config():
    config_path = CONFIG_DIR / "config.json"
    models_path = CONFIG_DIR / "models.json"
    config = {}
    if config_path.exists():
        with open(config_path, encoding="utf-8") as f:
            config = json.load(f)
        if not isinstance(config, dict):
            raise ValueError("config.json must contain a JSON object")

    if models_path.exists():
        with open(models_path, encoding="utf-8") as f:
            models = json.load(f)
    else:
        models = []
    return models, config.get("engines", {})


def _atomic_write_bytes(path, content):
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as f:
            temp_path = Path(f.name)
            f.write(content)
        os.replace(temp_path, path)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _persist_editable_config(models, engines):
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    config_path = CONFIG_DIR / "config.json"
    models_path = CONFIG_DIR / "models.json"

    config = {}
    if config_path.exists():
        with open(config_path, encoding="utf-8") as f:
            config = json.load(f)
        if not isinstance(config, dict):
            raise ValueError("config.json must contain a JSON object")
    config["engines"] = engines

    documents = {
        models_path: (json.dumps(models, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
        config_path: (json.dumps(config, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
    }
    originals = {
        path: path.read_bytes() if path.exists() else None for path in documents
    }
    staged = {}
    replaced = []
    try:
        for path, content in documents.items():
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False
            ) as f:
                staged[path] = Path(f.name)
                f.write(content)

        for path in documents:
            os.replace(staged[path], path)
            del staged[path]
            replaced.append(path)
    except Exception as exc:
        rollback_errors = []
        for path in reversed(replaced):
            try:
                original = originals[path]
                if original is None:
                    path.unlink(missing_ok=True)
                else:
                    _atomic_write_bytes(path, original)
            except OSError as rollback_error:
                rollback_errors.append(f"{path}: {rollback_error}")
        if rollback_errors:
            raise OSError(
                f"could not save configuration ({exc}); rollback failed for "
                + "; ".join(rollback_errors)
            ) from exc
        raise
    finally:
        for temp_path in staged.values():
            temp_path.unlink(missing_ok=True)


def find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def model_map_from_list(models):
    return {m["name"]: m for m in models}


# Ollama-only request fields that must reach the engine. /api/chat and
# /api/generate forward only model/messages/stream by default, which silently
# breaks thinking control ("think": false) and sampling options.
_THINK_OFF_LEVELS = {"", "false", "none", "off", "disabled"}

# Ollama "options" names -> OpenAI chat-completion fields. Entries that only
# make sense as engine launch flags (num_ctx, n_gpu_layers, ...) are skipped.
_OPTION_MAP = {
    "temperature": "temperature",
    "top_p": "top_p",
    "top_k": "top_k",
    "min_p": "min_p",
    "seed": "seed",
    "stop": "stop",
}


def _add_ollama_controls(body, out):
    """Map Ollama request fields onto their OpenAI equivalents in `out`.

    `think` (bool or effort level name) becomes `chat_template_kwargs.enable_thinking`
    or a top-level `reasoning_effort`; `chat_template_kwargs` passes through; the
    common `options` entries are copied over. Engines that do not understand a
    field ignore it (llama.cpp) or answer 400 (Basalt), so only values the
    client actually sent are forwarded.
    """
    kwargs = dict(body.get("chat_template_kwargs") or {})
    think = body.get("think")
    if think is not None:
        if isinstance(think, str):
            level = think.strip().lower()
            if level in _THINK_OFF_LEVELS:
                kwargs["enable_thinking"] = False
            elif level not in ("true", "on"):
                out["reasoning_effort"] = think.strip()
        elif not think:
            kwargs["enable_thinking"] = False
    if kwargs:
        out["chat_template_kwargs"] = kwargs
    options = body.get("options")
    if isinstance(options, dict):
        for src, dst in _OPTION_MAP.items():
            if src in options:
                out[dst] = options[src]
        num_predict = options.get("num_predict")
        if isinstance(num_predict, int) and num_predict > 0:
            out.setdefault("max_tokens", num_predict)


def ollama_chat_body_to_openai(body):
    out = {
        "model": body.get("model", ""),
        "messages": body.get("messages", []),
        "stream": body.get("stream", False),
    }
    _add_ollama_controls(body, out)
    return out


def _upstream_timing(data):
    """Extract token counts and durations from upstream response.
    Non-streaming has 'usage', streaming final chunk has 'timings'."""
    usage = data.get("usage", {})
    timings = data.get("timings", {})
    pc = usage.get("prompt_tokens") or timings.get("prompt_n") or 0
    ec = usage.get("completion_tokens") or timings.get("predicted_n") or 0
    p_ms = timings.get("prompt_ms", 0)
    e_ms = timings.get("predicted_ms", 0)
    out = {
        "prompt_eval_count": pc,
        "eval_count": ec,
        "prompt_eval_duration": int(p_ms * 1_000_000) if p_ms else 0,
        "eval_duration": int(e_ms * 1_000_000) if e_ms else 0,
        "total_duration": int((p_ms + e_ms) * 1_000_000) if (p_ms or e_ms) else 0,
    }
    return out


def openai_chunk_to_ollama(data):
    choice = (data.get("choices") or [{}])[0]
    delta = choice.get("delta", {})
    finish = choice.get("finish_reason")
    content = delta.get("content", "")
    role = delta.get("role", "assistant")
    is_done = finish is not None

    message = {"role": role, "content": content}
    thinking = delta.get("reasoning_content") or delta.get("reasoning")
    if thinking:
        message["thinking"] = thinking
    out = {
        "message": message,
        "done": is_done,
    }
    if is_done:
        out["done_reason"] = finish
        out.update(_upstream_timing(data))
    return out


def openai_full_to_ollama(data, model_name):
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message", {})
    message = {
        "role": msg.get("role", "assistant"),
        "content": msg.get("content", ""),
    }
    thinking = msg.get("reasoning_content") or msg.get("reasoning")
    if thinking:
        message["thinking"] = thinking
    return {
        "model": model_name,
        "message": message,
        "done": True,
        "done_reason": choice.get("finish_reason", "stop"),
        **_upstream_timing(data),
    }


def openai_chunk_to_ollama_generate(data):
    choice = (data.get("choices") or [{}])[0]
    delta = choice.get("delta", {})
    finish = choice.get("finish_reason")
    content = delta.get("content", "")
    is_done = finish is not None

    out = {"response": content, "done": is_done}
    if is_done:
        out["done_reason"] = finish
        out.update(_upstream_timing(data))
    return out


def openai_full_to_ollama_generate(data, model_name):
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message", {})
    return {
        "model": model_name,
        "response": msg.get("content", ""),
        "done": True,
        "done_reason": choice.get("finish_reason", "stop"),
        **_upstream_timing(data),
    }


class ModelProcess:
    def __init__(self, config, models):
        self.config = config
        self.models = models
        self._model_index = model_map_from_list(models)
        self._process = None
        self._port = None
        self._current_model = None
        self._idle_timer = None
        self._lock = asyncio.Lock()
        self._ready_event = asyncio.Event()
        self._active_requests = 0
        self._log_task = None
        # Monitor state: the engine type and port are known from the moment a
        # spawn starts, so /monitor can describe a model that is still loading.
        self._engine_type = None
        self._pending_model = None
        self._pending_port = None
        self._generation = 0

    def find_model(self, name):
        return self._model_index.get(name)

    def set_configuration(self, config, models):
        self.config = config
        self.models = models
        self._model_index = model_map_from_list(models)

    @property
    def current(self):
        return self._current_model

    def monitor_target(self):
        """Snapshot for /monitor, taken without self._lock.

        ensure_model() holds the lock for the whole load, so a monitor request
        must never wait on it. These fields are assigned from the event loop,
        so reading them is consistent enough; a concurrent swap only means the
        proxy retries against the new port (the served page reloads itself).
        """
        ready = self._current_model is not None and self._port is not None
        return {
            "engine": self._engine_type,
            "model": self._current_model or self._pending_model,
            "port": self._port if ready else self._pending_port,
            "ready": ready,
            "generation": self._generation,
        }

    def keepalive(self):
        """Restart the idle timer: used by /monitor when monitor_keepalive is on."""
        if self._current_model is not None:
            self._reset_idle()

    async def ensure_model(self, model_name):
        async with self._lock:
            if self._current_model == model_name and self._is_alive():
                self._reset_idle()
                return self._port

            model = self.find_model(model_name)
            if not model:
                raise ValueError(f"Unknown model: {model_name}")

            await self._kill_processes()
            await self._stop_locked()
            port = find_free_port()
            cmd, engine_type = self._build_cmd(model, port)
            engine_label = model.get("engine") or "llama-server"
            # Publish monitor state before the (possibly long) load so
            # /monitor can report "starting" instead of "no model".
            self._engine_type = engine_type
            self._pending_model = model_name
            self._pending_port = port
            self._generation += 1
            logger.info(
                "Spawning %s with engine %s (%s) on port %d",
                model_name,
                engine_label,
                engine_type,
                port,
            )
            logger.debug("Command: %s", " ".join(cmd))

            # Basalt's launcher and Strata's server start the engine as a
            # child. A process group lets us stop the whole tree later.
            spawn_kwargs = {}
            if os.name == "nt":
                spawn_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                spawn_kwargs["start_new_session"] = True

            try:
                self._process = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    **spawn_kwargs,
                )
            except FileNotFoundError as exc:
                if model.get("engine"):
                    hint = f'"engines"."{engine_label}"."server" in config.json'
                else:
                    hint = '"llama-server" in config.json'
                raise RuntimeError(f"'{cmd[0]}' not found; check {hint}") from exc
            except OSError as exc:
                raise RuntimeError(f"failed to start '{cmd[0]}': {exc}") from exc

            # Drain output from the very first moment: the engine writes a lot
            # while loading and blocks if the pipe buffer fills up. Basalt's
            # and Strata's Python servers log to stdout, llama.cpp logs to
            # stderr; merging both into one pipe keeps the tail useful for
            # error messages.
            tail = collections.deque(maxlen=40)
            self._log_task = asyncio.create_task(
                self._drain_output(self._process, tail, engine_label)
            )
            try:
                await self._wait_ready(
                    port, self._process, tail, engine_label, engine_type
                )
            except BaseException:
                await self._stop_locked()
                raise

            self._port = port
            self._current_model = model_name
            self._reset_idle()
            return port

    async def _kill_processes(self):
        """Kill configured processes (e.g. Steam) to free memory before a load.

        Best effort: a non-zero exit just means the process wasn't running,
        which is fine. Failures here must never block a model load.
        """
        names = self.config.get("kill_processes") or []
        for raw in names:
            name = str(raw).strip()
            if not name:
                continue
            if os.name == "nt":
                image = name if name.lower().endswith(".exe") else name + ".exe"
                cmd = ["taskkill", "/F", "/T", "/IM", image]
            else:
                cmd = ["pkill", "-x", name]
            try:
                killer = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                code = await killer.wait()
            except (FileNotFoundError, OSError) as exc:
                logger.debug("Could not kill '%s': %s", name, exc)
                continue
            if code == 0:
                logger.info("Killed %s to free memory before model load", name)
            else:
                logger.debug("taskkill/pkill for '%s' exited %s (not running?)", name, code)

    def _is_alive(self):
        return self._process is not None and self._process.returncode is None

    def _build_cmd(self, model, port):
        binary, engine_params, engine_type = self._resolve_engine(model)
        host = "127.0.0.1"
        if engine_type == "basalt":
            self._validate_basalt_params(model.get("params", {}))
            cmd = [
                binary,
                "serve",
                *engine_params,
                "--model",
                model["path"],
                "--alias",
                model["name"],
                "--host",
                host,
                "--port",
                str(port),
            ]
        elif engine_type == "strata":
            self._validate_strata_params(model.get("params", {}))
            # `strata serve` is the foreground form of Strata's server. The
            # engine's params select the model with --profile or --config.
            cmd = [
                binary,
                "serve",
                *engine_params,
                "--host",
                host,
                "--port",
                str(port),
            ]
        else:
            cmd = [
                binary,
                *engine_params,
                "-m",
                model["path"],
                "--host",
                host,
                "--port",
                str(port),
            ]
        for key, value in model.get("params", {}).items():
            flag = key if key.startswith("-") else f"--{key}"
            if isinstance(value, bool):
                if value:
                    cmd.append(flag)
            else:
                cmd.extend([flag, str(value)])
        return cmd, engine_type

    def _resolve_engine(self, model):
        """Return the executable, fixed arguments and type for a model.

        A model may reference a named engine from config.json's "engines"
        object. Without an "engine" key, the global "llama-server" and
        "llama-params" settings are used. Named engines default to
        "type": "llamacpp"; "type": "basalt" launches Basalt's server and
        "type": "strata" launches Strata's foreground server.
        """
        engine_name = model.get("engine")
        if engine_name is None:
            binary = self.config["llama-server"]
            params = self.config.get("llama-params", [])
            self._validate_engine_params(params, '"llama-params"')
            return binary, params, "llamacpp"

        if not isinstance(engine_name, str) or not engine_name:
            raise ValueError('"engine" must be a non-empty string')

        engines = self.config.get("engines", {})
        if not isinstance(engines, dict):
            raise ValueError('"engines" must be an object')

        engine = engines.get(engine_name)
        if not isinstance(engine, dict):
            raise ValueError(
                f'unknown engine "{engine_name}"; define it in "engines" in config.json'
            )

        binary = engine.get("server")
        if not isinstance(binary, str) or not binary:
            raise ValueError(
                f'engine "{engine_name}" must define a non-empty "server" string'
            )

        params = engine.get("params", [])
        self._validate_engine_params(
            params, f'"engines"."{engine_name}"."params"'
        )

        raw_type = str(engine.get("type", "llamacpp")).strip().lower()
        engine_type = _ENGINE_TYPE_ALIASES.get(raw_type)
        if engine_type is None:
            raise ValueError(
                f'engine "{engine_name}" has unknown "type" {engine.get("type")!r}; '
                'use "llamacpp", "basalt" or "strata"'
            )
        if engine_type == "basalt":
            self._validate_basalt_engine_params(
                params, f'"engines"."{engine_name}"."params"'
            )
        elif engine_type == "strata":
            self._validate_strata_engine_params(
                params, f'"engines"."{engine_name}"."params"'
            )
        return binary, params, engine_type

    @staticmethod
    def _validate_basalt_params(params):
        for key in params:
            name = key.lstrip("-").split("=", 1)[0]
            if name in _BASALT_MANAGED_PARAMS:
                raise ValueError(
                    f'"{key}" is managed by llm for basalt models; '
                    'remove it from "params"'
                )

    @staticmethod
    def _validate_basalt_engine_params(params, label):
        for param in params:
            if not param.startswith("-"):
                continue
            name = param.lstrip("-").split("=", 1)[0]
            if name in _BASALT_MANAGED_PARAMS:
                raise ValueError(
                    f'{label} must not contain "{param}"; '
                    'llm sets model, alias, host and port itself'
                )

    @staticmethod
    def _validate_strata_params(params):
        for key in params:
            name = key.lstrip("-").split("=", 1)[0]
            if name in _STRATA_RESERVED_PARAMS:
                raise ValueError(
                    f'"{key}" is reserved by llm for strata models; '
                    'remove it from "params"'
                )

    @staticmethod
    def _validate_strata_engine_params(params, label):
        selected = set()
        for param in params:
            if not param.startswith("-"):
                continue
            name = param.lstrip("-").split("=", 1)[0]
            if name in _STRATA_RESERVED_PARAMS - _STRATA_SELECTION_PARAMS:
                raise ValueError(
                    f'{label} must not contain "{param}"; '
                    'llm sets host and port itself and the API key belongs '
                    'in the Strata run config'
                )
            if name in _STRATA_SELECTION_PARAMS:
                selected.add(name)
        if not selected:
            raise ValueError(
                f'{label} must contain "--profile NAME" or "--config PATH" '
                'to select the Strata model'
            )

    @staticmethod
    def _validate_engine_params(params, label):
        if not isinstance(params, list) or not all(
            isinstance(param, str) for param in params
        ):
            raise ValueError(f"{label} must be an array of strings")

    async def _wait_ready(self, port, proc, tail, label, engine_type="llamacpp"):
        """Wait until the engine reports healthy.

        Fails fast with the child's own output when it dies (bad flag, missing
        model file, OOM, ...) instead of polling a dead process until timeout.
        Basalt and Strata answer /health while they are still loading, so
        their JSON is checked for the loaded/loading flags.
        """
        timeout = self.config.get("load_timeout", 300)
        url = f"http://127.0.0.1:{port}/health"
        deadline = time.monotonic() + timeout
        last_error = None

        async with aiohttp.ClientSession() as sess:
            while time.monotonic() < deadline:
                if proc.returncode is not None:
                    await self._await_log_drain()
                    raise RuntimeError(
                        f"{label} exited with code {proc.returncode}: "
                        f"{self._tail_text(tail, label)}"
                    )
                try:
                    async with sess.get(
                        url, timeout=aiohttp.ClientTimeout(total=2)
                    ) as resp:
                        if resp.status == 200:
                            if engine_type in ("basalt", "strata"):
                                data = await self._health_json(resp)
                                if engine_type == "basalt":
                                    loading = bool(data.get("loading"))
                                else:
                                    # Strata: "loaded" is false until the
                                    # engine has the model in memory.
                                    loading = data.get("loaded") is False
                                if loading:
                                    last_error = "loading"
                                else:
                                    logger.info("Model ready on port %d", port)
                                    return
                            else:
                                logger.info("Model ready on port %d", port)
                                return
                        elif resp.status != 503:
                            last_error = f"HTTP {resp.status}"
                except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                    last_error = exc
                await asyncio.sleep(0.5)

        await self._await_log_drain()
        raise TimeoutError(
            f"model not ready after {timeout}s ({last_error}); "
            f"{self._tail_text(tail, label)}"
        )

    @staticmethod
    async def _health_json(resp):
        """Read an engine's /health body without making a bad body fatal."""
        try:
            data = await resp.json(content_type=None)
        except (ValueError, aiohttp.ContentTypeError):
            return {}
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _tail_text(tail, label):
        lines = [line for line in tail if line][-8:]
        return " | ".join(lines) if lines else f"no output from {label}"

    async def _await_log_drain(self, wait=1.0):
        task = self._log_task
        if task is None or task.done():
            return
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=wait)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            pass

    async def stop(self):
        async with self._lock:
            await self._stop_locked()

    async def reset(self):
        """Force-stop the current model so the next request respawns a fresh one."""
        logger.warning("Resetting model process (self-heal)")
        async with self._lock:
            await self._stop_locked()

    async def health_ok(self):
        """Return True if the current upstream answers /health, False otherwise."""
        if not self._is_alive() or self._port is None:
            return False
        url = f"http://127.0.0.1:{self._port}/health"
        try:
            async with aiohttp.ClientSession() as sess:
                async with sess.get(url, timeout=aiohttp.ClientTimeout(total=5)) as resp:
                    return resp.status == 200
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
            return False

    async def reset_if_unhealthy(self):
        """Reset the model only if it is dead or unresponsive, so a single bad
        request does not tear down a working server."""
        if self._current_model is None:
            return
        if not self._is_alive() or not await self.health_ok():
            await self.reset()

    async def watchdog(self):
        """Periodically verify the loaded model is responsive and reset it if it
        gets stuck (e.g. after a transient network/system hiccup)."""
        interval = self.config.get("watchdog_interval", 15)
        threshold = self.config.get("watchdog_failures", 3)
        fails = 0
        while True:
            await asyncio.sleep(interval)
            if self._current_model is None or not self._is_alive():
                fails = 0
                continue
            if await self.health_ok():
                fails = 0
                continue
            fails += 1
            logger.warning("Upstream health check failed (%d/%d)", fails, threshold)
            if fails >= threshold:
                logger.error("Upstream unresponsive; resetting model")
                await self.reset()
                fails = 0

    async def _stop_locked(self):
        if self._idle_timer:
            self._idle_timer.cancel()
            self._idle_timer = None
        proc = self._process
        if proc is not None and proc.returncode is None:
            logger.info(
                "Stopping model %s", self._current_model or f"pid {proc.pid}"
            )
            await self._terminate_tree(proc)
        if self._log_task is not None:
            self._log_task.cancel()
            try:
                await self._log_task
            except (asyncio.CancelledError, Exception):
                pass
            self._log_task = None
        self._process = None
        self._port = None
        self._current_model = None
        self._engine_type = None
        self._pending_model = None
        self._pending_port = None

    async def _terminate_tree(self, proc):
        """Stop the engine and every child it spawned.

        Basalt's launcher and Strata's server run the engine as a child.
        Terminating only the parent would leave the server (and its VRAM)
        behind, so kill the whole tree.
        """
        if os.name == "nt":
            try:
                killer = await asyncio.create_subprocess_exec(
                    "taskkill",
                    "/F",
                    "/T",
                    "/PID",
                    str(proc.pid),
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                await killer.wait()
            except (FileNotFoundError, OSError):
                proc.terminate()
        else:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                proc.terminate()

        try:
            await asyncio.wait_for(proc.wait(), timeout=10)
        except asyncio.TimeoutError:
            logger.warning("Killing unresponsive process")
            if os.name == "nt":
                proc.kill()
            else:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    proc.kill()
            await proc.wait()

    def acquire(self):
        self._active_requests += 1
        self._cancel_idle()

    def release(self):
        self._active_requests -= 1
        if self._active_requests < 0:
            self._active_requests = 0
        self._reset_idle()

    def _cancel_idle(self):
        if self._idle_timer:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _reset_idle(self):
        self._cancel_idle()
        if self._active_requests > 0:
            return
        timeout = self.config.get("idle_timeout", 600)
        if timeout > 0:
            loop = asyncio.get_running_loop()
            self._idle_timer = loop.call_later(
                timeout, lambda: asyncio.create_task(self.stop())
            )

    async def _drain_output(self, proc, tail, label):
        pipe = proc.stdout
        if not pipe:
            return
        # Engines log to stderr; Basalt's and Strata's Python servers log to
        # stdout. Both are merged into stdout. Show them at INFO by default so
        # they are visible without --verbose. Set "llama_log_level" in
        # config.json to change the level.
        level = self._child_log_level()
        try:
            while True:
                line = await pipe.readline()
                if not line:
                    break
                text = _ANSI_RE.sub("", line.decode(errors="replace")).strip()
                if not text:
                    continue
                tail.append(text)
                logger.log(level, "[%s] %s", label, text)
        except (asyncio.CancelledError, Exception):
            pass
        finally:
            if hasattr(pipe, "close"):
                try:
                    pipe.close()
                except OSError:
                    pass

    def _child_log_level(self):
        name = str(self.config.get("llama_log_level", "info")).strip().upper()
        if name in ("OFF", "NONE", "DISABLED"):
            return logging.CRITICAL + 1
        level = logging.getLevelName(name)
        return level if isinstance(level, int) else logging.INFO


class Server:
    def __init__(self, config, models):
        self.config = config
        self.models = models
        self.mp = ModelProcess(config, models)
        self._config_lock = asyncio.Lock()

    @staticmethod
    def _validate_editable_config(models, engines, current_config):
        if not isinstance(models, list) or not models:
            raise ValueError("models must be a non-empty JSON array")
        if not isinstance(engines, dict):
            raise ValueError("engines must be a JSON object")

        config = dict(current_config)
        config["engines"] = engines
        validator = ModelProcess(config, models)

        for name in engines:
            if not isinstance(name, str) or not name.strip():
                raise ValueError("engine names must be non-empty strings")
            try:
                validator._resolve_engine({"engine": name})
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f'engine "{name}": {exc}') from exc

        names = set()
        for index, model in enumerate(models):
            label = f"models[{index}]"
            if not isinstance(model, dict):
                raise ValueError(f"{label} must be a JSON object")
            name = model.get("name")
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f'{label} must have a non-empty "name"')
            if name in names:
                raise ValueError(f'duplicate model name "{name}"')
            names.add(name)
            if not isinstance(model.get("params", {}), dict):
                raise ValueError(f'model "{name}" params must be a JSON object')
            _validate_model_metadata(model, f'model "{name}"')
            try:
                _, _, engine_type = validator._resolve_engine(model)
                if engine_type != "strata" and not model.get("path"):
                    raise ValueError('"path" is required for this engine')
                if engine_type != "strata" and not isinstance(model["path"], str):
                    raise ValueError('"path" must be a string for this engine')
                validator._build_cmd(model, 1)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f'model "{name}": {exc}') from exc

        return config

    async def handle_api_version(self, request):
        return web.json_response({"version": VERSION})

    async def handle_v1_models(self, request):
        data = [
            {"id": m["name"], "object": "model", "created": int(time.time()), "owned_by": "llm"}
            for m in self.models
        ]
        return web.json_response({"object": "list", "data": data})

    async def handle_api_tags(self, request):
        models_list = []
        for m in self.models:
            info = {"name": m["name"]}
            p = m.get("path", "")
            if os.path.exists(p):
                info["size"] = os.path.getsize(p)
            models_list.append(info)
        return web.json_response({"models": models_list})

    async def handle_api_show(self, request):
        body = await request.json()
        model_name = body.get("model", "")
        model = self.mp.find_model(model_name)
        if not model:
            return web.json_response({"error": f"model '{model_name}' not found"}, status=404)
        params = model.get("params", {})
        # llama.cpp uses ctx-size; Basalt uses max-context. Strata keeps the
        # context in its own run config, so use context_length for it. A model
        # may also declare context_length explicitly for any engine.
        ctx = (
            model.get("context_length")
            or params.get("ctx-size")
            or params.get("max-context")
            or params.get("max_context")
            or 4096
        )
        try:
            ctx = int(ctx)
        except (TypeError, ValueError):
            ctx = 4096
        # Optional per-model max output tokens, reported with Ollama's
        # Modelfile vocabulary (num_predict).
        parameters = f"num_ctx {ctx}"
        max_tokens = model.get("max_tokens")
        if (
            isinstance(max_tokens, int)
            and not isinstance(max_tokens, bool)
            and max_tokens > 0
        ):
            parameters += f"\nnum_predict {max_tokens}"
        payload = {
            "model_info": {"llama.context_length": ctx},
            "parameters": parameters,
            "model": {"name": model["name"]},
            "capabilities": self._capabilities(model),
        }
        # Forward the optional Ollama-standard "thinking" object. Tolerate
        # hand-edited models.json: only forward it when values is a list.
        thinking = model.get("thinking")
        if (
            isinstance(thinking, dict)
            and isinstance(thinking.get("values"), list)
            and thinking["values"]
        ):
            payload["thinking"] = thinking
        thinking_control = model.get("thinking_control")
        if thinking_control in THINKING_CONTROL_MODES:
            payload["thinking_control"] = thinking_control
        return web.json_response(payload)

    @staticmethod
    def _capabilities(model):
        """Ollama-style capabilities for clients (pi-ollama reads "thinking"
        and "vision" from /api/show).

        An explicit "capabilities" list in models.json wins; otherwise vision
        is inferred from --mmproj/vision params and thinking from the absence
        of a "reasoning": "off" param.
        """
        caps = model.get("capabilities")
        if isinstance(caps, list):
            return [str(c) for c in caps]
        params = model.get("params", {})
        keys = {str(k).lstrip("-").lower() for k in params}
        out = []
        if "mmproj" in keys or "vision" in keys:
            out.append("vision")
        if str(params.get("reasoning", "")).strip().lower() not in ("off", "false", "none", "disabled"):
            out.append("thinking")
        return out

    # ------------------------------------------------------------- /monitor

    async def handle_root(self, request):
        """Serve the landing page linking to the monitor and configuration."""
        return web.Response(
            text=_HOME_PAGE,
            content_type="text/html",
            charset="utf-8",
            headers={"Cache-Control": "no-store"},
        )

    async def handle_config_page(self, request):
        return web.Response(
            text=_CONFIG_PAGE,
            content_type="text/html",
            charset="utf-8",
            headers={"Cache-Control": "no-store"},
        )

    async def handle_config_api_get(self, request):
        try:
            models, engines = _read_editable_config()
        except (OSError, ValueError) as exc:
            return web.json_response(
                {"error": f"could not read configuration files: {exc}"},
                status=500,
                headers={"Cache-Control": "no-store"},
            )
        return web.json_response(
            {"models": models, "engines": engines},
            headers={"Cache-Control": "no-store"},
        )

    async def handle_config_api_post(self, request):
        try:
            body = await request.json()
        except (ValueError, UnicodeDecodeError) as exc:
            return web.json_response(
                {"error": f"request body must be valid JSON: {exc}"}, status=400
            )
        if not isinstance(body, dict):
            return web.json_response(
                {"error": "request body must be a JSON object"}, status=400
            )

        models = body.get("models")
        engines = body.get("engines")
        async with self._config_lock:
            try:
                config = self._validate_editable_config(
                    models, engines, self.config
                )
            except ValueError as exc:
                return web.json_response({"error": str(exc)}, status=400)

            await self.mp.stop()
            try:
                _persist_editable_config(models, engines)
            except (OSError, ValueError) as exc:
                return web.json_response(
                    {"error": f"could not save configuration: {exc}"}, status=500
                )

            self.config = config
            self.models = models
            self.mp.set_configuration(config, models)

        return web.json_response(
            {"models": models, "engines": engines, "stopped": True}
        )

    async def handle_monitor_info(self, request):
        """Internal JSON for the fallback page and the injected reload script."""
        target = self.mp.monitor_target()
        return web.json_response(
            {
                "engine": target["engine"],
                "model": target["model"],
                "ready": target["ready"],
                "generation": target["generation"],
                "available": self._monitor_available(target),
            },
            headers={"Cache-Control": "no-store"},
        )

    async def handle_monitor(self, request):
        target = self.mp.monitor_target()
        if self._monitor_available(target):
            tab = "#tab=hw" if target["engine"] == "basalt" else "#monitor"
            # The trailing slash matters: the engine pages resolve their
            # assets and fetches relative to /monitor/.
            raise web.HTTPFound(f"/monitor/{tab}")
        if target["engine"] in ("basalt", "strata"):
            return self._monitor_page(target, "starting")
        if target["engine"] == "llamacpp":
            return self._monitor_page(target, "llama")
        return self._monitor_page(target, "none")

    async def handle_monitor_proxy(self, request):
        """Reverse-proxy the active engine's own HTML monitor under /monitor/."""
        if request.method not in ("GET", "HEAD") and not self.config.get(
            "monitor_allow_control", False
        ):
            return web.json_response(
                {
                    "error": 'the monitor is read-only; set "monitor_allow_control": '
                    "true in config.json to allow this request"
                },
                status=403,
            )

        target = self.mp.monitor_target()
        engine = target["engine"]
        tail = request.match_info.get("tail", "")
        document = tail in ("", "index.html")

        if engine not in ("basalt", "strata"):
            if document:
                return self._monitor_page(
                    target, "llama" if engine == "llamacpp" else "none"
                )
            return web.json_response(
                {"error": "no engine monitor for this model"}, status=404
            )

        # Strata's request-monitor page uses absolute /web and /api URLs, so it
        # cannot live under the prefix; send it back to the Monitor tab.
        if engine == "strata" and tail == "api-monitor":
            raise web.HTTPFound("/monitor/#monitor")

        if not target["ready"] or target["port"] is None:
            if document:
                return self._monitor_page(target, "starting")
            return web.json_response(
                {"error": "the engine is still starting"}, status=503
            )

        if self.config.get("monitor_keepalive", False):
            self.mp.keepalive()

        # Keep the upstream path percent-encoded; only strip the prefix.
        raw_path = request.rel_url.raw_path
        prefix = "/monitor/"
        tail_raw = raw_path[len(prefix):] if raw_path.startswith(prefix) else ""
        if ".." in tail_raw.split("/"):
            return web.json_response({"error": "invalid path"}, status=400)
        url = f"http://127.0.0.1:{target['port']}/{tail_raw}"
        if request.query_string:
            url += "?" + request.query_string

        # Never forward the client's Host/Origin/Referer/Cookie/Authorization:
        # aiohttp sets Host to 127.0.0.1:<port>, an IP, which passes Basalt's
        # and Strata's DNS-rebinding check.
        headers = {"Accept-Encoding": "identity"}
        for name in (
            "Accept",
            "Accept-Language",
            "Range",
            "If-None-Match",
            "If-Modified-Since",
        ):
            value = request.headers.get(name)
            if value:
                headers[name] = value
        headers.setdefault("Accept", "*/*")

        body = None
        if request.method not in ("GET", "HEAD"):
            body = await request.read()
            content_type = request.headers.get("Content-Type")
            if content_type:
                headers["Content-Type"] = content_type

        static = tail_raw.startswith(("web/", "fonts/"))
        try:
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=None, sock_connect=5)
            ) as sess:
                async with sess.request(
                    request.method,
                    url,
                    headers=headers,
                    data=body,
                    allow_redirects=False,
                ) as upstream:
                    return await self._relay_monitor(
                        request, upstream, target, static
                    )
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
            logger.debug("Monitor upstream error for %s: %s", url, exc)
            if document:
                return self._monitor_page(target, "starting")
            return web.json_response(
                {"error": f"engine monitor unavailable: {exc}"},
                status=502,
                headers={"Cache-Control": "no-store"},
            )

    async def _relay_monitor(self, request, upstream, target, static):
        content_type = upstream.headers.get("Content-Type", "").lower()
        is_html = "text/html" in content_type

        if is_html and request.method != "HEAD":
            raw = await upstream.read()
            text = self._rewrite_monitor_html(
                raw.decode("utf-8", "replace"), target
            )
            resp = web.Response(status=upstream.status, text=text)
            self._copy_monitor_headers(upstream, resp)
            content_type = (
                upstream.headers.get("Content-Type") or "text/html"
            )
            if "charset" not in content_type.lower():
                content_type += "; charset=utf-8"
            resp.headers["Content-Type"] = content_type
            if not static:
                resp.headers["Cache-Control"] = "no-store"
            return resp

        resp = web.StreamResponse(status=upstream.status)
        self._copy_monitor_headers(upstream, resp)
        if not static:
            resp.headers["Cache-Control"] = "no-store"
        # A redirect from the engine points at its own root; keep the browser
        # inside the prefix so the page keeps working.
        location = upstream.headers.get("Location")
        if location and location.startswith("/") and not location.startswith("//"):
            resp.headers["Location"] = "/monitor" + location

        await resp.prepare(request)
        if request.method != "HEAD":
            try:
                async for chunk in upstream.content.iter_any():
                    await resp.write(chunk)
            except (
                ConnectionResetError,
                ClientConnectionResetError,
                aiohttp.ClientError,
                OSError,
            ):
                pass  # browser closed the tab; the session closes upstream
        try:
            await resp.write_eof()
        except (ConnectionResetError, OSError):
            pass
        return resp

    @staticmethod
    def _copy_monitor_headers(upstream, resp):
        for name, value in upstream.headers.items():
            if name.lower() in _HOP_BY_HOP:
                continue
            try:
                resp.headers[name] = value
            except (ValueError, TypeError):
                pass

    @staticmethod
    def _rewrite_monitor_html(text, target):
        """Point the engine's absolute URLs at /monitor/ and add a watcher.

        The main Basalt/Strata pages already use relative URLs; this also fixes
        Basalt's /api-monitor page and reloads the tab when the model changes or
        is unloaded, so a stale page never talks to a different engine.
        """
        text = _ABS_URL_RE.sub(r"\1/monitor/", text)
        text = _CSS_URL_RE.sub(r"\1/monitor/", text)
        served = json.dumps(
            {
                "gen": int(target.get("generation") or 0),
                "engine": target.get("engine"),
            }
        )
        script = (
            "<script>(function(){var served="
            + served
            + ";function poll(){fetch('/_monitor/info',{cache:'no-store'})"
            ".then(function(r){return r.json();}).then(function(i){"
            "if(i.generation!==served.gen||i.engine!==served.engine){"
            "location.replace('/monitor');}}).catch(function(){});}"
            "setInterval(poll,2000);})();</script>"
        )
        index = text.lower().rfind("</body>")
        if index >= 0:
            return text[:index] + script + text[index:]
        return text + script

    @staticmethod
    def _monitor_available(target):
        return target["ready"] and target["engine"] in ("basalt", "strata")

    def _monitor_page(self, target, kind):
        engine = target.get("engine")
        model = target.get("model") or ""
        if kind == "llama":
            title = "No live monitor for llama.cpp"
            message = (
                "llama.cpp does not expose a live monitor (VRAM, tokens per "
                "second). Load a Basalt or Strata model to use this page."
            )
            badge, color = "llama.cpp", "#f0b429"
        elif kind == "starting":
            title = "Starting the engine"
            message = (
                "The engine is starting. This page switches to its monitor as "
                "soon as it is ready."
            )
            badge, color = "starting", "#4c9aff"
        else:
            title = "No model loaded"
            message = (
                "No model is loaded. Load one from your client and this page "
                "switches to its monitor automatically."
            )
            badge, color = "idle", "#8b95a7"

        meta = []
        if model:
            meta.append(f"model <code>{html.escape(model)}</code>")
        if engine:
            meta.append(f"engine <code>{html.escape(str(engine))}</code>")
        meta_text = " &middot; ".join(meta) or "No active engine"

        watcher = (
            "<script>(function(){var served={engine:%s,available:%s,gen:%s};"
            "function check(){fetch('/_monitor/info',{cache:'no-store'})"
            ".then(function(r){return r.json();}).then(function(i){"
            "if(i.engine!==served.engine||i.available!==served.available"
            "||i.generation!==served.gen){"
            "location.replace('/monitor');}}).catch(function(){});}"
            "setInterval(check,3000);})();</script>"
            % (
                json.dumps(engine),
                "true" if self._monitor_available(target) else "false",
                int(target.get("generation") or 0),
            )
        )

        page = _MONITOR_PAGE.safe_substitute(
            title=html.escape(title),
            message=html.escape(message),
            badge=html.escape(badge),
            color=color,
            meta=meta_text,
            script=watcher,
        )
        return web.Response(
            text=page,
            content_type="text/html",
            charset="utf-8",
            headers={"Cache-Control": "no-store"},
        )

    async def _ensure(self, model_name):
        async with self._config_lock:
            if not self.mp.find_model(model_name):
                logger.warning("Model '%s' is not configured", model_name)
                return web.json_response(
                    {"error": f"unknown model: {model_name}"}, status=404
                )
            try:
                return await self.mp.ensure_model(model_name)
            except Exception as exc:
                logger.error("Model '%s' failed to load: %s", model_name, exc)
                logger.debug("Load failure details", exc_info=True)
                return web.json_response(
                    {"error": f"model '{model_name}' failed to load: {exc}"},
                    status=503)

    async def handle_v1_chat(self, request):
        body = await request.json()
        model = self.mp.find_model(body.get("model", ""))
        _normalize_thinking_control(model, body)
        return await self._proxy(request, body, "/v1/chat/completions")

    async def _call_upstream(self, sess, url, body):
        """POST to upstream via session, retrying on transient 503 loading errors."""
        for attempt in range(120):
            upstream = await sess.post(url, json=body)
            if upstream.status != 503:
                return upstream
            err_text = await upstream.text()
            if "loading" not in err_text.lower() or attempt == 119:
                return upstream
            upstream.release()
            await asyncio.sleep(0.5)

    async def handle_api_chat(self, request):
        self.mp.acquire()
        try:
            body = await request.json()
            model_name = body.get("model", "")
            stream = body.get("stream", False)

            port = await self._ensure(model_name)
            if isinstance(port, web.Response):
                return port

            url = f"http://127.0.0.1:{port}/v1/chat/completions"
            openai_body = ollama_chat_body_to_openai(body)
            _normalize_thinking_control(self.mp.find_model(model_name), openai_body)

            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=None, sock_connect=15)
            ) as sess:
                upstream = await self._call_upstream(sess, url, openai_body)
                async with upstream:
                    if upstream.status != 200:
                        err_text = await upstream.text()
                        return web.json_response(
                            {"error": f"upstream error ({upstream.status}): {err_text}"},
                            status=upstream.status,
                        )
                    if stream:
                        return await self._stream_translate(
                            request, upstream, openai_chunk_to_ollama
                        )
                    data = await upstream.json()
                    return web.json_response(openai_full_to_ollama(data, model_name))
        except (ConnectionResetError, ClientConnectionResetError) as exc:
            logger.debug("Client disconnected during api/chat: %s", exc)
            return web.json_response({"error": "connection reset"}, status=499)
        except (asyncio.TimeoutError, aiohttp.ClientError, OSError) as exc:
            logger.error("Upstream error in api/chat: %s", exc)
            await self.mp.reset_if_unhealthy()
            return web.json_response({"error": f"upstream error: {exc}"}, status=502)
        finally:
            self.mp.release()

    async def handle_api_generate(self, request):
        self.mp.acquire()
        try:
            body = await request.json()
            model_name = body.get("model", "")
            prompt = body.get("prompt", "")
            stream = body.get("stream", False)

            port = await self._ensure(model_name)
            if isinstance(port, web.Response):
                return port

            url = f"http://127.0.0.1:{port}/v1/chat/completions"
            openai_body = {
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "stream": stream,
            }
            _add_ollama_controls(body, openai_body)
            _normalize_thinking_control(self.mp.find_model(model_name), openai_body)

            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=None, sock_connect=15)
            ) as sess:
                upstream = await self._call_upstream(sess, url, openai_body)
                async with upstream:
                    if upstream.status != 200:
                        err_text = await upstream.text()
                        return web.json_response(
                            {"error": f"upstream error ({upstream.status}): {err_text}"},
                            status=upstream.status,
                        )
                    if stream:
                        return await self._stream_translate(
                            request, upstream, openai_chunk_to_ollama_generate
                        )
                    data = await upstream.json()
                    return web.json_response(openai_full_to_ollama_generate(data, model_name))
        except (ConnectionResetError, ClientConnectionResetError) as exc:
            logger.debug("Client disconnected during api/generate: %s", exc)
            return web.json_response({"error": "connection reset"}, status=499)
        except (asyncio.TimeoutError, aiohttp.ClientError, OSError) as exc:
            logger.error("Upstream error in api/generate: %s", exc)
            await self.mp.reset_if_unhealthy()
            return web.json_response({"error": f"upstream error: {exc}"}, status=502)
        finally:
            self.mp.release()

    async def _proxy(self, request, body, path):
        self.mp.acquire()
        try:
            model_name = body.get("model", "")
            stream = body.get("stream", False)

            port = await self._ensure(model_name)
            if isinstance(port, web.Response):
                return port
            url = f"http://127.0.0.1:{port}{path}"

            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=None, sock_connect=15)
            ) as sess:
                async with sess.post(url, json=body) as upstream:
                    resp = web.StreamResponse(
                        status=upstream.status,
                        headers={
                            "Content-Type": upstream.headers.get(
                                "Content-Type", "text/event-stream" if stream else "application/json"
                            ),
                        },
                    )
                    await resp.prepare(request)
                    async for chunk in upstream.content.iter_any():
                        try:
                            await resp.write(chunk)
                        except (ConnectionResetError, ClientConnectionResetError):
                            return resp
                    return resp
        except (ConnectionResetError, ClientConnectionResetError) as exc:
            logger.debug("Client disconnected during proxy: %s", exc)
            return web.json_response({"error": "connection reset"}, status=499)
        except (asyncio.TimeoutError, aiohttp.ClientError, OSError) as exc:
            logger.error("Upstream error in proxy: %s", exc)
            await self.mp.reset_if_unhealthy()
            return web.json_response({"error": f"upstream error: {exc}"}, status=502)
        finally:
            self.mp.release()

    async def _stream_translate(self, request, upstream, translator):
        resp = web.StreamResponse(
            status=200,
            headers={"Content-Type": "application/x-ndjson", "Cache-Control": "no-cache"},
        )
        await resp.prepare(request)

        buf = b""
        try:
            async for chunk in upstream.content.iter_any():
                buf += chunk
                while b"\n\n" in buf:
                    raw, buf = buf.split(b"\n\n", 1)
                    for line in raw.split(b"\n"):
                        line = line.strip()
                        if not line or not line.startswith(b"data: "):
                            continue
                        payload = line[6:]
                        if payload.strip() == b"[DONE]":
                            continue
                        try:
                            openai_data = json.loads(payload)
                        except json.JSONDecodeError:
                            continue
                        ollama_data = translator(openai_data)
                        try:
                            await resp.write((json.dumps(ollama_data) + "\n").encode())
                        except (ConnectionResetError, ClientConnectionResetError):
                            return resp
        except (ConnectionResetError, ClientConnectionResetError, aiohttp.ClientError, OSError):
            pass
        return resp


@web.middleware
async def cors_middleware(request, handler):
    if request.method == "OPTIONS":
        return web.Response(
            status=200,
            headers={
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                "Access-Control-Allow-Headers": "Content-Type, Authorization",
                "Access-Control-Max-Age": "86400",
            },
        )
    return await handler(request)


async def cors_headers(request, response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"


@web.middleware
async def error_middleware(request, handler):
    try:
        return await handler(request)
    except web.HTTPException:
        raise
    except Exception:
        logger.exception("Unhandled error processing %s %s", request.method, request.path)
        return web.json_response({"error": "internal server error"}, status=500)

def create_app(config, models):
    sv = Server(config, models)
    app = web.Application(
        middlewares=[cors_middleware, error_middleware],
        client_max_size=config.get("max_body_size", DEFAULT_CONFIG["max_body_size"]),
    )
    app.on_response_prepare.append(cors_headers)
    app.on_shutdown.append(lambda _: sv.mp.stop())

    async def _start_watchdog(app):
        app["watchdog"] = asyncio.create_task(sv.mp.watchdog())

    async def _stop_watchdog(app):
        task = app.get("watchdog")
        if task:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    app.on_startup.append(_start_watchdog)
    app.on_cleanup.append(_stop_watchdog)

    app.router.add_get("/", sv.handle_root)
    app.router.add_get("/api/tags", sv.handle_api_tags)
    app.router.add_post("/api/tags", sv.handle_api_tags)
    app.router.add_get("/api/version", sv.handle_api_version)
    app.router.add_post("/api/show", sv.handle_api_show)
    app.router.add_post("/api/chat", sv.handle_api_chat)
    app.router.add_post("/api/generate", sv.handle_api_generate)
    app.router.add_get("/v1/models", sv.handle_v1_models)
    app.router.add_post("/v1/chat/completions", sv.handle_v1_chat)

    # Engine monitor: /monitor redirects to the right tab, /monitor/<tail>
    # proxies the engine's own UI (assets, /metrics, SSE) in read-only mode.
    app.router.add_get("/monitor", sv.handle_monitor)
    app.router.add_route("*", "/monitor/{tail:.*}", sv.handle_monitor_proxy)
    app.router.add_get("/_monitor/info", sv.handle_monitor_info)
    app.router.add_get("/config", sv.handle_config_page)
    app.router.add_get("/api/config", sv.handle_config_api_get)
    app.router.add_post("/api/config", sv.handle_config_api_post)

    return app


# Transient OS network errors that must not crash the event loop: the interface
# went down/changed (sleep/wake, VPN, WiFi drop). We log and keep running.
_BENIGN_NET_ERRNOS = {
    errno.ENETDOWN, errno.ENETUNREACH, errno.ENETRESET, errno.ECONNABORTED,
    errno.EHOSTDOWN, errno.EHOSTUNREACH, errno.EADDRNOTAVAIL, errno.ENOTCONN,
    errno.EPIPE,
}


def _suppress_pipe_errors(loop, context):
    exc = context.get("exception")
    msg = context.get("message", "")
    if isinstance(exc, ConnectionResetError) and "connection_lost" in msg:
        logger.debug("Suppressed pipe transport error (benign Windows cleanup)")
        return
    if isinstance(exc, OSError) and exc.errno in _BENIGN_NET_ERRNOS:
        logger.warning("Transient network error in event loop (%s); continuing", exc)
        return
    loop.default_exception_handler(context)


async def _serve(config, models):
    """Run the server with a supervisor that rebinds the listening socket if the
    network device is unavailable (e.g. after a transient network failure)."""
    loop = asyncio.get_running_loop()
    loop.set_exception_handler(_suppress_pipe_errors)

    app = create_app(config, models)
    runner = web.AppRunner(app)
    await runner.setup()
    host, port = config["host"], config["port"]

    stop = asyncio.Event()
    for sig in (getattr(signal, "SIGINT", None), getattr(signal, "SIGTERM", None)):
        if sig is None:
            continue
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:
            pass  # Windows / unsupported

    backoff = 1
    try:
        while not stop.is_set():
            site = web.TCPSite(runner, host, port, reuse_address=True)
            try:
                await site.start()
            except OSError as exc:
                logger.error(
                    "Failed to bind %s:%d (%s); retrying in %ds", host, port, exc, backoff
                )
                try:
                    await asyncio.wait_for(stop.wait(), timeout=backoff)
                except asyncio.TimeoutError:
                    pass
                backoff = min(backoff * 2, 30)
                continue
            logger.info("Listening on %s:%d", host, port)
            backoff = 1
            await stop.wait()
    finally:
        await runner.cleanup()


def main():
    parser = argparse.ArgumentParser(description="llm server for llama.cpp")
    parser.add_argument("command", nargs="?", default="serve", help="Command (serve)")
    parser.add_argument("--port", type=int, help="Override server port")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")

    args = parser.parse_args()
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname).1s %(message)s")

    config, models = load_config()
    if not models:
        logger.warning("No models configured in %s", CONFIG_DIR / "models.json")
        sys.exit(1)

    if args.port:
        config["port"] = args.port

    logger.info("Starting llm on %s:%d", config["host"], config["port"])
    try:
        asyncio.run(_serve(config, models))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
