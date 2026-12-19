# Changelog

All notable changes to this project will be documented in this file.

## [0.1.0]

Current release line (the version reported by `GET /api/version`).

### Features

- Single-file Ollama- and OpenAI-compatible inference proxy (`llm.py`, only dependency: `aiohttp`).
- Heterogeneous engine management: llama.cpp (any build), Basalt (`.basalt` NVFP4 packs), Strata (profiles/run configs) as subprocesses.
- On-demand engine spawn, automatic model swapping (full process-tree kill), idle-timeout unload to free VRAM.
- Ollama-standard metadata synthesis (`/api/show`: context, capabilities, thinking levels, `num_predict`, `thinking_control`) and `reasoning_effort` → engine wire-format translation.
- Web configuration editor (`/config`, `/api/config`) and live engine monitor (`/monitor`, reverse proxy).
- Launchers for Windows (`llm.bat`), macOS/Linux (`llm`) and macOS menu bar app (`llm_tray.py`, `llm.app`, `llm_service.app`).