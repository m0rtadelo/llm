# llm — Agent instructions

## Project status

Single-file server (`llm.py`), deployed and smoke-tested on macOS and Windows;
cross-platform by design (POSIX process-group kill / Windows `taskkill`).

## Target

- **OS**: macOS, Linux and Windows (cross-platform)
- **Single script**: `llm.py` (the server)
- **Wrappers** (portable; no hardcoded personal paths):
  - Windows: `%USERPROFILE%\llm.bat` calling `llm.py`
  - macOS/Linux: `llm` shell script (activates `.venv` when present — override with `LLM_VENV` — and runs `~/.config/llm/llm.py`)
- **macOS extras**: `llm_tray.py` (rumps menu bar app), `llm.app` / `llm_service.app` bundles. Bundles resolve the repo relative to themselves (override with `LLM_HOME`) and optionally prepend `LLM_LLAMA_BIN` to `PATH`.
- **Config dir**: `~/.config/llm/` (macOS/Linux) or `%USERPROFILE%\.config\llm\` (Windows)
  - `config.json` — server options (port, host, idle_timeout, load_timeout, llama_log_level, max_body_size, `monitor_allow_control`, `monitor_keepalive`, default `llama-server` binary and `llama-params`, `kill_processes` (processes killed before spawning an engine to free memory, e.g. `["steam"]`), plus named `engines` each with `server`, optional `type` (`llamacpp` default, `basalt` or `strata`) and `params`). Set `host` to `"0.0.0.0"` to accept remote connections; `"127.0.0.1"` for local-only.
  - `models.json` — array of model definitions, each with `name`, `path` (optional for Strata models), `params` (engine CLI flags per model), optional `context_length` (reported by `/api/show`), optional `capabilities` (e.g. `["thinking", "vision"]`; otherwise inferred from `params` — `--mmproj`/`vision` for vision, `reasoning: "off"` disables thinking), optional metadata reported by `/api/show` — `thinking` (`{"values": [...], "default": "..."}`, Ollama shape) and `max_tokens` (positive integer, reported as Modelfile `num_predict`) — plus optional `thinking_control` (`"chat-template"` or absent; tells the proxy how to translate the client's standard OpenAI `reasoning_effort` into the engine's wire format), and an optional `engine` naming an entry from `config.json → engines` (falls back to the default engine)
- **Port**: 11434
- **Dependencies**: Python 3.10+, `pip install aiohttp`; macOS menu bar app also needs `rumps`

## Architecture

Proxy server that manages the configured inference engine as a subprocess:

1. Spawns the configured engine (the model's `engine` or the default `llama-server`/`llama-params`) plus model arguments on first request for a model. `type: "llamacpp"` runs `<server> -m <path> --host 127.0.0.1 --port <random>`; `type: "basalt"` runs `<server> serve --model <pack> --alias <name> --host 127.0.0.1 --port <random>`; `type: "strata"` runs `<server> serve [params] --host 127.0.0.1 --port <random>`, where `params` must select the model with `--profile` or `--config`.
2. Kills previous instance (and its child process tree) when switching models
3. Idle timeout unloads model after N seconds of inactivity
4. Streams requests/responses through to the child process

## Endpoints required

| Endpoint | Format | Notes |
|---|---|---|
| `POST /v1/chat/completions` | OpenAI | For opencode, pi.dev, etc. |
| `GET /v1/models` | OpenAI | Returns configured models |
| `POST /api/chat` | Ollama | Streaming NDJSON: `{ message: { content }, done }`. `think`, `chat_template_kwargs` and common `options` (temperature, top_p, top_k, min_p, seed, stop, num_predict) are forwarded to the engine. |
| `POST /api/generate` | Ollama | Ollama generate endpoint |
| `POST /api/show` | Ollama | Returns model info including context length. Respond with `{ model_info: { "llama.context_length": <ctx-size> }, parameters: "num_ctx <ctx-size>" }` using the model's `context_length`, then `params.ctx-size`, then `params.max-context`, then `params.max_context`, or a fallback of 4096. Includes `capabilities`; appends `num_predict <max_tokens>` to `parameters` when the model declares `max_tokens`; forwards the model's optional Ollama-standard `thinking` object (`{"values": [...], "default": "..."}`) and `thinking_control` when present. Required by ollamaChat. |
| `GET /api/tags` | Ollama | Returns `{ models: [{ name, size? }] }` — names from model config, size from file when present |
| `GET /api/version` | Ollama | Returns `{ version }` |
| `GET /` | — | `302` to `/monitor`. |
| `GET /monitor` | HTML | `302` to `/monitor/#tab=hw` (Basalt) or `/monitor/#monitor` (Strata); a self-contained fallback page for llama.cpp or no model. |
| `GET/HEAD /monitor/{tail}` | HTML/any | Reverse proxy of the active engine's UI: `/monitor/` → `/`, `/monitor/web/...` → `/web/...`, `/monitor/metrics` → `/metrics`, SSE streams. Read-only unless `monitor_allow_control`. Never forwards client Host/Origin/Referer/Cookie/Authorization. |
| `GET /_monitor/info` | JSON | Internal state (`engine`, `model`, `ready`, `generation`, `available`) for the fallback page and the auto-reload script. |

## Cross-platform

Developed on macOS, target is Windows. Differences to handle:

| Concern | macOS | Windows |
|---|---|---|
| Binary name | `llama-server` | `llama-server.exe` |
| Config dir | `~/.config/llm/` | `%USERPROFILE%\.config\llm\` |
| Process kill | process group (`SIGTERM`/`SIGKILL`) | `taskkill /F /T` (whole tree, including Basalt's Python server and engine) |
| Wrapper | `llm` shell script | `llm.bat` (generate both) |

Use `pathlib.Path.home() / ".config" / "llm"` for cross-platform config path resolution.

## opencode integration

Configured as a custom OpenAI-compatible provider in `opencode.json` using `@ai-sdk/openai-compatible` with `baseURL: http://localhost:11434/v1`. Each model in `models.json` gets its own entry under `provider.models`. Run `/models` in opencode to switch between them.
