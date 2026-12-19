# llm

A lightweight, Ollama- and OpenAI-compatible proxy and model lifecycle manager for local inference engines — [llama.cpp](https://github.com/ggml-org/llama.cpp), Basalt, Strata, or any custom build. It exposes a single endpoint (default `http://localhost:11434`) that dynamically launches a configurable engine per model, swaps models on demand, and unloads them after an idle timeout.

Point any Ollama or OpenAI-compatible client (opencode, pi.dev, Continue, editors using `ollamaChat`, etc.) at it and switch between your local GGUF models without running a full Ollama installation.

## Why this project

Local inference tooling today forces a compromise:

- **Full servers (Ollama, vLLM, LM Studio, etc.)** bundle one inference engine and dictate how models are packaged and loaded. Fine for standard GGUF/Safetensors setups, but they cannot orchestrate *heterogeneous* engines — custom llama.cpp builds with experimental features (MTP, ternary quantization), NVFP4 pack formats, or speculative-decoding runtimes — and they keep models resident in VRAM whether you need them or not.
- **Raw engine servers (plain `llama-server`)** give you full control but no lifecycle: you spawn, port-manage, swap and kill processes by hand every time you change models, and every client must know each engine's native API and flags.

`llm` sits between the two. It is a **model lifecycle manager behind a standard API**: one URL that speaks both Ollama and OpenAI, per-model engine selection (llama.cpp, Basalt, Strata, or any custom build), on-demand spawn on swap, and automatic unload on idle so VRAM is only spent on the model actually in use. The entire server is a single ~80 KB Python file with one dependency (`aiohttp`), so it is easy to audit, fork, and adapt to engines that do not exist yet.

### How it compares

| | `llm` | Ollama | vLLM / SGLang | LM Studio | llama-swap |
|---|---|---|---|---|---|
| Single-file, minimal deps | ✅ (~80 KB, aiohttp) | ❌ (Go app + models) | ❌ (heavy Python stack) | ❌ (GUI app) | ✅ (small) |
| Ollama API | ✅ | ✅ (native) | ❌ | partial | ❌ |
| OpenAI API | ✅ | partial | ✅ | ✅ | ❌ |
| Multi-engine orchestration (llama.cpp + non-llama.cpp) | ✅ | ❌ (one engine) | ❌ (one engine) | ❌ (one engine) | ❌ (llama.cpp only) |
| Custom/experimental engine builds | ✅ (any binary) | ❌ | ❌ | ❌ | ✅ (llama.cpp builds only) |
| On-demand load + idle VRAM release | ✅ | ❌ (keep-alive model) | ❌ (always resident) | manual | ✅ |
| Web config editor / live monitor | ✅ | ❌ | ❌ | ✅ (GUI) | ❌ |
| Production serving features (batching, multi-GPU, metrics) | ❌ (by design) | partial | ✅ | ❌ | ❌ |

The last row is the honest trade-off: `llm` is not trying to be a serving platform for concurrent production traffic. It targets the **power-user / homelab / single-workstation** scenario, where the goal is to run whatever exotic engine a model needs, on one GPU, with zero manual process management and standard client APIs.

### Who is it for

- Anyone with a GPU machine whose models live in formats or engines that stock tools cannot load (custom llama.cpp builds, NVFP4 packs, speculative-decoding runtimes).
- People who want one LAN endpoint that *any* Ollama- or OpenAI-compatible client can point at, with model switching handled by the server.
- tinkerers who want to read, patch, or extend the whole server in one sitting — one file, no build step.

## Features

- **Ollama-compatible API** — `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/version`.
- **OpenAI-compatible API** — `/v1/chat/completions`, `/v1/models`.
- **On-demand model loading** — spawns the configured engine on a random free port on first request for a model.
- **Automatic model swapping** — kills the previous instance when a different model is requested.
- **Idle timeout** — unloads the active model after `idle_timeout` seconds of inactivity to free memory/VRAM.
- **Streaming** — NDJSON streaming for Ollama endpoints, SSE passthrough for OpenAI.
- **Per-model llama.cpp flags** — each model carries its own CLI parameters (context size, GPU layers, KV cache quant, flash attention, etc.).
- **Per-model engine** — run llama.cpp for some models, Basalt for others, or Strata for others, selected per model in `models.json` while keeping a global default.
- **Web configuration** — use `/config` to edit models and named engines, then apply them without restarting the service.
- **Live monitor** — `/monitor` proxies the active Basalt or Strata UI (hardware, VRAM, tokens/s, live cards) on the proxy's own port; llama.cpp shows a message instead. Read-only by default.
- **CORS enabled** — works from browser-based clients.
- **Single file** — the whole server is [llm.py](llm.py); only dependency is `aiohttp`.

## Requirements

- Python 3.10+
- `pip install aiohttp`
- A built `llama-server` binary (from llama.cpp) on `PATH` or referenced by full path in the config; alternatively, configure `llama.exe` with the `serve` subcommand
- One or more GGUF model files
- Optional: a Basalt installation (`basalt.exe` / `basalt`) for models that use the `basalt` engine. Basalt requires its own `.basalt` model packs and a supported GPU (Blackwell / CUDA 13 for the current releases).
- Optional: a Strata installation (`strata` / `strata.exe`) for models that use the `strata` engine. `llm` runs `strata serve`, the foreground server, so Strata must have a saved profile or run config for the model.
- macOS menu bar app only: `pip install rumps`

## Installation

The server reads its configuration from `~/.config/llm/` on both platforms:

- macOS/Linux: `~/.config/llm/`
- Windows: `%USERPROFILE%\.config\llm\`

1. Copy `llm.py` into the config directory:

   - macOS/Linux: `~/.config/llm/llm.py`
   - Windows: `%USERPROFILE%\.config\llm\llm.py`

2. Create `config.json` and `models.json` in that directory (see below).

3. Install the dependency:

   ```sh
   pip install aiohttp
   ```

### Configuration — `config.json`

```json
{
  "llama-server": "llama-server",
  "llama-params": [],
  "port": 11434,
  "host": "0.0.0.0",
  "idle_timeout": 300,
  "load_timeout": 600,
  "llama_log_level": "info",
  "engines": {},
  "max_body_size": 33554432,
  "monitor_allow_control": false,
  "monitor_keepalive": false
}
```

| Key | Description |
|---|---|
| `llama-server` | Executable name or full path, such as `llama-server.exe` or `llama.exe` on Windows. |
| `llama-params` | Array of string arguments inserted immediately after the executable and before the model arguments. Use `["serve"]` with `llama.exe` to launch the `serve` subcommand. |
| `port` | Port the proxy listens on. Default `11434`. |
| `host` | `0.0.0.0` to accept remote connections; `127.0.0.1` for local-only. |
| `idle_timeout` | Seconds of inactivity before the active model is unloaded. `0` disables auto-unload. |
| `load_timeout` | Seconds to wait for the engine to report healthy after spawning. Default `600`. |
| `llama_log_level` | Log level for engine stderr output: `info` (default), `debug`, `warning`, or `off` to silence it. |
| `max_body_size` | Maximum HTTP request body size in bytes. Default `33554432` (32 MiB). Increase for image-to-text requests: images are sent base64-encoded, which inflates the JSON body by ~4/3, so 1-2 MB images need ~3-4 MB of headroom beyond the 1 MiB default. |
| `engines` | Named alternative engines. Each key is an engine name with a `server` executable, an optional `type` (`llamacpp` by default, `basalt` or `strata`), and optional `params` array of strings. Models select one with `"engine"`. |
| `monitor_allow_control` | If `true`, `/monitor` passes every HTTP method to the engine, including the UI's Load/Unload and chat buttons. Default `false` (read-only): only `GET` and `HEAD` are proxied. |
| `monitor_keepalive` | If `true`, requests to `/monitor` count as activity and keep the model loaded. Default `false`: a monitor tab still respects `idle_timeout`. |

#### Alternative engines

Define additional engines in `config.json` and select them per model. A named engine replaces both `llama-server` and `llama-params` for that model. The optional `type` says how `llm` builds the command line:

| `type` | Command `llm` runs |
|---|---|
| `llamacpp` (default) | `<server> [params] -m <path> --host 127.0.0.1 --port <port> [model params]` |
| `basalt` | `<server> serve [params] --model <path> --alias <name> --host 127.0.0.1 --port <port> [model params]` |
| `strata` | `<server> serve [params] --host 127.0.0.1 --port <port> [model params]` — `params` must include `--profile NAME` or `--config PATH` |

**llama.cpp engine**

```json
{
  "llama-server": "llama-server",
  "llama-params": [],
  "port": 11434,
  "host": "0.0.0.0",
  "idle_timeout": 300,
  "load_timeout": 600,
  "llama_log_level": "info",
  "engines": {
    "llama.cpp-1": {
      "server": "C:\\llama.cpp-1\\llama-server.exe",
      "params": []
    }
  }
}
```

Then reference the engine by name in `models.json`:

```json
{
  "name": "deepseek-coder",
  "path": "D:\\models\\deepseek-coder.gguf",
  "engine": "llama.cpp-1",
  "params": {
    "ctx-size": 8192,
    "n-gpu-layers": 50
  }
}
```

**Basalt engine**

```json
{
  "llama-server": "llama-server",
  "llama-params": [],
  "port": 11434,
  "host": "0.0.0.0",
  "idle_timeout": 300,
  "load_timeout": 1200,
  "llama_log_level": "info",
  "engines": {
    "basalt": {
      "server": "C:\\basalt\\basalt.exe",
      "type": "basalt",
      "params": []
    }
  }
}
```

Then use a `.basalt` pack and set `context_length` so `/api/show` reports the right context window to Ollama clients:

```json
{
  "name": "qwen3.8-flash-next",
  "path": "D:\\models\\Qwen3.8-FN-NVFP4-DQ6_K.basalt",
  "engine": "basalt",
  "context_length": 262144,
  "params": {
    "gpu": "0",
    "max-context": 262144,
    "kv": "int8",
    "vision": "dynamic"
  }
}
```

Notes:

- `llm` sets `--model`, `--alias`, `--host` and `--port` for Basalt. Do not put those, `--config`, `--api-key` or `--api-key-file` in the engine's or model's `params`.
- `--alias` is set to the model's `name`, so pi/opencode use the same name that `/api/tags` and `/v1/models` list.
- Basalt `params` are passed through as flags, for example `gpu`, `gpu-mode`, `max-context`, `kv`, `parallel`, `vision`.
- `context_length` is metadata for `/api/show`. If omitted, `llm` falls back to `params.ctx-size`, then `params.max-context`, then `params.max_context`, then `4096`.
- Basalt answers `/health` while it is still loading. `llm` reads the JSON `loading` flag and waits until it is false. Large packs can take a long time to load, so raise `load_timeout`.
- Basalt's launcher starts the Python server and the engine as child processes. On Windows `llm` stops the whole tree with `taskkill /T`; on Linux/macOS it uses a process group. Switching models therefore does not leave the old engine holding VRAM.

**Strata engine**

Strata exposes an OpenAI-compatible server. `llm` uses `strata serve`, the foreground form. Do not use `strata launch`: it starts a background service and returns, so it does not fit `llm`'s per-model spawn/stop lifecycle.

Create the Strata profile or run config once, then point an engine at it. `--profile` takes a saved profile name; `--config` takes a `strata-<model>.json` path:

```json
{
  "engines": {
    "strata-qwen": {
      "server": "strata",
      "type": "strata",
      "params": ["--profile", "launch-qwen"]
    }
  }
}
```

Then reference the engine from `models.json`. The Strata run config already contains the model path, so `path` is optional; when present it is only used for the size reported by `/api/tags`:

```json
{
  "name": "qwen3.8-flash-next",
  "engine": "strata-qwen",
  "context_length": 262144
}
```

Notes:

- `llm` runs `<server> serve [engine params] --host 127.0.0.1 --port <port> [model params]`.
- The engine's `params` must contain `--profile NAME` or `--config PATH`. Do not put `--host` or `--port` there; `llm` sets them.
- A model's `params` are passed to `strata serve`, not to the Strata engine. Engine flags (context, KV cache, GPU, vision, etc.) belong in the Strata run config.
- The Strata profile must be local and must not require an API key, because `llm` does not send one. Create it with `strata launch ... --access local --no-api-key` (then `strata launch --stop`) or set `"api_key": "none"` in the run config.
- Set Strata's `idle_unload_s` to `0`; `llm` unloads the model by stopping the server after `idle_timeout`.
- Strata answers `/health` while it is loading. `llm` reads the JSON `loaded` flag and waits until it is true. Large models can take a long time, so raise `load_timeout`.
- If the Strata run config enables `strict_model`, use the same model name in `models.json` or add it to the config's `aliases`.
- Strata's server runs the engine as a child. On Windows `llm` stops the whole tree with `taskkill /T`; on Linux/macOS it uses a process group, so switching models does not leave the old engine holding VRAM.

If `engine` is omitted, the global `llama-server` and `llama-params` are used. An unknown engine name or type fails the model load with a clear error.

### Configuration — `models.json`

An array of model definitions. Each `params` entry is passed to the selected engine as a CLI flag (keys are prefixed with `--` unless they already start with `-`; boolean `true` becomes a bare flag). An optional `engine` key selects a named engine defined in `config.json`; otherwise the default engine is used. An optional `context_length` sets the context window reported by `/api/show`; it is metadata only and is not passed to the engine. An optional `capabilities` list (e.g. `["thinking", "vision"]`) overrides what `/api/show` reports; without it, `vision` is inferred from `--mmproj`/`vision` params and `thinking` is reported unless `params.reasoning` is `"off"`. For a Strata model, `path` is optional because the Strata profile or run config already names the model file.

```json
[
  {
    "name": "codellama",
    "path": "C:\\Users\\you\\models\\codellama-34b.Q4_K_M.gguf",
    "params": {
      "-ctk": "q4_0",
      "-ctv": "q4_0",
      "--flash-attn": "on",
      "--reasoning-budget": 256,
      "temp": 0.2,
      "ctx-size": 4096,
      "n-gpu-layers": 35
    }
  },
  {
    "name": "deepseek-coder",
    "path": "D:\\models\\deepseek-coder.gguf",
    "params": {
      "ctx-size": 8192,
      "n-gpu-layers": 50,
      "threads": 8,
      "temp": 0.1
    }
  }
]
```

The context length reported via `/api/show` comes from `context_length`, then `params.ctx-size`, then `params.max-context`, with a fallback of `4096`.

Two optional metadata fields are reported by `/api/show` using Ollama's standard shapes, so clients can configure a model without per-client overrides:

- `thinking` — Ollama's thinking object: `{"values": [...], "default": "..."}` with model-defined level names (as in Ollama). `default` is optional and must be one of `values`.
- `max_tokens` — positive integer, reported as the Modelfile `num_predict` parameter in the `parameters` string (Ollama has no dedicated field for max output tokens).

A third optional field tells the proxy how the engine consumes the client's standard OpenAI `reasoning_effort`, so any standard client works without per-family client configuration:

- absent (default) — pass-through: `reasoning_effort` reaches the engine as-is.
- `"chat-template"` — the proxy synthesizes `chat_template_kwargs` `{"enable_thinking": <bool>, "reasoning_effort": <level|None>}` from the received `reasoning_effort` (off/false/none/... disable thinking). Applies to `/v1/chat/completions`, `/api/chat` and `/api/generate`.

`/api/show` then reports `parameters: "num_ctx 512000\nnum_predict 512000"`, a top-level `thinking` object and `thinking_control` when set. All fields are validated when saving via `/config`.

Params are passed through verbatim, so they must exist in the engine build you run. If a flag was removed upstream, the process exits immediately and the proxy returns the child's own error. For example, recent llama.cpp builds replaced `--no-mmap` / `--mlock` with `--load-mode none|mlock|mmap|auto`.

## Running

Run directly with Python:

```sh
python ~/.config/llm/llm.py serve
```

Options:

- `--port PORT` — override the configured port.
- `--verbose` / `-v` — enable debug logging.

### Wrappers

- **Windows** — [llm.bat](llm.bat) calls the script from `%USERPROFILE%\.config\llm\llm.py`. Place it at `%USERPROFILE%\llm.bat` and run `llm serve`.
- **macOS/Linux** — the [llm](llm) shell script activates the project virtualenv (override with `LLM_VENV`) and runs the script from `~/.config/llm/llm.py`.

### macOS menu bar app

[llm_tray.py](llm_tray.py) provides a `rumps`-based menu bar app to start/stop the server and open the browser. Two `.app` bundles are included:

- `llm_service.app` — launches the tray app ([llm_tray.py](llm_tray.py)).
- `llm.app` — launches the server directly (`llm.py serve`).

Both bundles resolve the repo relative to themselves (override with `LLM_HOME`), activate its virtualenv when present, and optionally prepend `LLM_LLAMA_BIN` to `PATH` so the server finds `llama-server`.

## API reference

### Ollama-compatible

| Endpoint | Method | Notes |
|---|---|---|
| `/api/chat` | POST | Streaming NDJSON (`{ message: { content }, done }`) or single JSON response. `think`, `chat_template_kwargs` and common `options` are forwarded to the engine. |
| `/api/generate` | POST | Prompt-based generation, streaming or single response. |
| `/api/tags` | GET/POST | Returns `{ models: [{ name, size? }] }` from your config. |
| `/api/show` | POST | Returns `{ model_info: { "llama.context_length" }, parameters, capabilities }`. |
| `/api/version` | GET | Returns `{ version }`. |

### OpenAI-compatible

| Endpoint | Method | Notes |
|---|---|---|
| `/v1/chat/completions` | POST | Proxied to the upstream engine; streaming SSE passthrough. |
| `/v1/models` | GET | Returns configured models in OpenAI list format. |

### Web UI

| Endpoint | Method | Notes |
|---|---|---|
| `/` | GET | Landing page with links to the Monitor and Configuration pages. |
| `/config` | GET | Configuration editor for `models.json` and the `engines` section of `config.json`. |
| `/api/config` | GET | Reads the editable models and engine settings from disk. |
| `/api/config` | POST | Validates and saves models and engines, then stops the active engine and applies the new settings. Other `config.json` settings are preserved. |

### Monitor

| Endpoint | Method | Notes |
|---|---|---|
| `/monitor` | GET | Redirects to the active engine's live monitor tab: `#tab=hw` for Basalt, `#monitor` for Strata. |
| `/monitor/...` | GET/HEAD | Reverse proxy of the engine's own UI: the HTML page, `web/` and `fonts/` assets, `/health`, `/metrics`, `/api/...` and the SSE streams. Real-time updates keep working. |
| `/_monitor/info` | GET | Internal JSON (`engine`, `model`, `ready`, `generation`, `available`) used by the fallback page and the auto-reload script. |

`/monitor` is a pass-through to the engine's HTML, not a JSON snapshot: you get the same cards, VRAM charts and tokens/s the engine's own page shows, updated live while the model works. Both engines bind their UI to `127.0.0.1` on an ephemeral port, so the proxy is the only way to reach it from the LAN.

Behaviour:

- **Read-only.** Only `GET` and `HEAD` are proxied; `POST`/`PUT`/`DELETE` return `403` so the engine UI's Load/Unload/chat cannot diverge from `llm`'s model lifecycle. Set `"monitor_allow_control": true` to pass every method through.
- **No keepalive by default.** Monitor requests do not reset the idle timer, so an open tab still lets `idle_timeout` unload the model. Set `"monitor_keepalive": true` to keep a watched model loaded.
- **No model / llama.cpp.** A self-contained page explains the state and switches to the monitor automatically when a Basalt or Strata model becomes ready.
- **Model changes.** The proxied page reloads itself when the active model changes or is unloaded, so a stale tab never talks to a different engine.
- **Strata's `/api-monitor` page** is not proxied (it uses absolute `/web` and `/api` URLs); it redirects back to the Monitor tab.

The endpoint has no authentication and exposes the engine's UI (model name, hardware, configuration) to anyone who can reach the proxy. Run `llm` on a trusted network, or keep `host` at `127.0.0.1`.

## How it works

1. On the first request for a model, the proxy picks a random free port and spawns the selected engine. For `type: "llamacpp"` (the default) it runs `<engine> -m <gguf> --host 127.0.0.1 --port <random>`; for `type: "basalt"` it runs `<engine> serve --model <pack> --alias <name> --host 127.0.0.1 --port <random>`; for `type: "strata"` it runs `<engine> serve [params] --host 127.0.0.1 --port <random>`, where `params` selects the Strata profile or run config. The model's `params` are appended. The engine is the model's `engine` entry when present, or the global `llama-server` otherwise.
2. It waits for the upstream `/health` endpoint before forwarding the request. For Basalt it also waits while the JSON reports `"loading": true`; for Strata it waits while `"loaded": false`; llama.cpp reports `loading` with HTTP 503.
3. Requests are translated between the Ollama and OpenAI formats as needed and streamed back to the client.
4. When a different model is requested, the current engine process tree is terminated before the new one starts.
5. After `idle_timeout` seconds with no active requests, the running model is unloaded.

## opencode integration

Configure `llm` as a custom OpenAI-compatible provider in `opencode.json` using `@ai-sdk/openai-compatible` with `baseURL: http://localhost:11434/v1`. Add one entry per model under `provider.models`, then run `/models` in opencode to switch between them.

## Tests

Unit tests cover the Ollama/OpenAI translation layer, request mapping (`think`, `options`, `chat_template_kwargs`) and engine command construction. They use only the standard library, so no extra dependency is needed:

```sh
python -m unittest discover -s tests -v
```

They also run under `pytest` if you have it installed (`python -m pytest tests`).

## Project layout

| File | Purpose |
|---|---|
| [llm.py](llm.py) | The proxy server (single file). |
| [tests/](tests/) | Unit tests (stdlib `unittest`, no extra deps). |
| [config.json](config.json) | Example server configuration. |
| [models.json](models.json) | Example model definitions. |
| [llm.bat](llm.bat) | Windows wrapper. |
| [llm](llm) | macOS/Linux wrapper. |
| [llm_tray.py](llm_tray.py) | macOS menu bar app. |
| `llm.app/`, `llm_service.app/` | macOS `.app` launchers. |
| [AGENTS.md](AGENTS.md) | Notes for AI coding agents. |
