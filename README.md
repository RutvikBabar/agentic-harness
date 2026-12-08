# Harness

> **About:** a local-first personal agent by Rutvik Babar, built on MCP + LangChain + LangGraph.
> It will combine Outlook, GitHub, an Obsidian vault (long-term memory) and a reference-docs
> folder behind one chat, with a swappable local or hosted model.
>
> **Status:** Phase 0 (scaffold) and Phase 1 (model factory + minimal chat agent) are done.
> Memory, tools, docs, GitHub and Outlook arrive in later phases. The full plan is in
> [PLAN.md](PLAN.md).

## What works today

- `harness chat`: chat with a local model, with per-thread history (in memory, for the life of the process)
- `harness doctor`: checks that config loads and the model answers
- Model profiles in `config/models.yaml`, switchable with no code change

## Setup

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), and [Ollama](https://ollama.com/) with a chat model pulled.

```bash
ollama pull qwen3:8b
```

```bash
uv sync
```

```bash
uv run harness doctor
```

```bash
uv run harness chat
```

If `uv` is not on your PATH on Windows, use `py -3.12 -m uv` in its place.

## Switching models

Profiles live in `config/models.yaml`. Pick one in any of these ways (highest priority first):

| How | Example |
|---|---|
| Command option | `uv run harness chat --profile local_alt` |
| Environment / `.env` | `HARNESS_MODEL_PROFILE=local_alt` |
| File default | `active:` in `config/models.yaml` |
| Mid-chat | `/model local_alt` |

Profiles shipped: `local_default` (Ollama `qwen3:8b`), `local_alt` (Ollama `llama3.1:8b`),
`local_openai_compat` (any OpenAI-compatible server, e.g. llama.cpp or LM Studio on port 8080),
and `hosted` (needs `uv sync --extra hosted`, a real model id, and `ANTHROPIC_API_KEY`).

## Chat commands

`/thread <id>` switch conversation, `/model <profile>` switch model, `/quit` exit.
`/tools`, `/memory`, `/forget` and `/why` are placeholders until their phases land.

## Development

```bash
uv run pytest
```

```bash
uv run ruff check . && uv run ruff format --check .
```

```bash
uv run mypy
```

Tests use a fake model, so they need neither Ollama nor network access.

## Secrets policy

- Real keys live only in `.env` (or other ignored files such as `*.key`, `*.pem`, `secrets.*`).
- Only `.env.example`, with empty values, is committed.
- The Obsidian vault (`vault/`) and runtime data (`data/`) are git-ignored.
- Before committing, check with `git status` that no secret file is staged.

## Layout

```
config/        models.yaml, servers.yaml (MCP registry), policy.yaml, prompts/
src/harness/   settings, model factory, graph, nodes/, cli
mcp_servers/   custom MCP servers (Phase 2 and 4)
docs/          drop reference files here (indexed from Phase 4)
tests/         unit/, integration/, fixtures/
```
