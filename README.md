# Harness

> **About:** a local-first personal agent by Rutvik Babar, built on MCP + LangChain + LangGraph.
> It will combine Outlook, GitHub, an Obsidian vault (long-term memory) and a reference-docs
> folder behind one chat, with a swappable local or hosted model.
>
> **Status:** Phases 0-4 are done: scaffold, model factory, chat agent, long-term memory in an
> Obsidian vault, the plug-and-play server registry with tool policy, and search over your
> reference documents. GitHub and Outlook arrive in later phases. The full plan is in
> [PLAN.md](PLAN.md).

## What works today

- `harness chat`: chat with a local model, with per-thread history (in memory, for the life of the process)
- **Long-term memory:** tell it a fact and it saves a note to the vault; ask in a new chat and it searches the vault
- **Reference documents:** drop a PDF, Word, Markdown, text or code file into `docs/`; ask about it and the answer cites the file and page
- **Plug-and-play servers:** enable or disable an MCP server in `config/servers.yaml`; no code change
- **Tool policy:** `config/policy.yaml` decides which tools the agent may use; `harness tools` shows the result
- `harness doctor`: checks config, the model, the vault, that each enabled MCP server starts, and how much of `docs/` is indexed
- Model profiles in `config/models.yaml`, switchable with no code change

## Setup

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), and [Ollama](https://ollama.com/) with a chat model pulled.

```bash
ollama pull qwen3:8b
```

```bash
ollama pull nomic-embed-text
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

## Memory

Memory is plain Markdown in an Obsidian vault, served by `mcp_servers/memory_server.py`.

- **Location:** `./vault` by default (git-ignored). Set `VAULT_PATH` in `.env` to use another folder, such as an existing Obsidian vault.
- **Layout:** `Memory/{Facts,Preferences,Decisions,Projects,People}/`, `Daily/`, `Summaries/`, plus a generated `_meta/index.md`.
- **Safe by design:** writes are confined to `Memory/`, `Daily/` and `Summaries/`; `..`, absolute paths and symlinks out of the vault are refused; text that looks like a key or password is not stored.
- **Reversible:** the vault is its own git repository and every change is committed. "Forgetting" moves a note to `_archive/`; nothing is deleted.
- **Editable:** open the vault in Obsidian and edit notes by hand. Hand-written notes are searchable and never overwritten.

Tool names are listed in [docs/TOOLS.md](docs/TOOLS.md).

## Reference documents

Put files in `docs/` and ask questions about them. Served by `mcp_servers/docs_server.py`.

- **File types:** PDF, Word (`.docx`), Markdown, plain text, and common code and config files. Scanned PDFs (images with no text layer) are skipped.
- **Indexing:** files are split into chunks of about 800 tokens and embedded with a local Ollama model (`nomic-embed-text`); the vectors live in `data/chroma`. Nothing leaves your machine.
- **Automatic and incremental:** the index is brought up to date each time `harness chat` starts. Only new or changed files are embedded again, and deleted files are removed.
- **Citations:** every search result carries its file path and location (page for PDFs, line range otherwise), and the agent is told to cite them.
- **Private by default:** everything in `docs/` except `TOOLS.md` is git-ignored. Set `DOCS_PATH` in `.env` to index another folder.
- **Read-only and confined:** the server can only read inside the docs folder; `..` and absolute paths are refused.

```bash
uv run harness reindex
```

That updates the index by hand, for example after adding a file while a chat is open, and lists
any file it had to skip and why.

The embedding model is set by `EMBED_MODEL` under `docs` in `config/servers.yaml`. Changing it
rebuilds the index. `EMBED_MODEL: "hash"` needs no model at all, but only matches exact words.

## Servers and tool policy

Two files control what the agent can do. Neither needs a code change.

**`config/servers.yaml`** lists the MCP servers. Set `enabled: true` or `false` on an entry to
add or remove all of that server's tools.

**`config/policy.yaml`** gives each tool one of three modes. Patterns are globs matched against
the tool's own name (`create_issue`), not the prefixed one.

| Mode | Meaning |
|---|---|
| `allow` | The agent can call the tool freely. |
| `ask` | The tool has side effects and needs your approval. Until the approval gate is built (Phase 5), these tools are listed but **not** given to the agent. |
| `hidden` | The agent never sees the tool. This is what `default_mode: read_only` does to any tool no pattern matches. |

If a tool matches both an `allow` and an `ask` pattern, `ask` wins. `max_tools_exposed` caps how
many tools the agent sees, since small local models get confused by long tool lists.

The agent sees each tool as `<server>_<tool>` (for example `memory_search_notes`), so two servers
can never clash on a name.

```bash
uv run harness tools
```

```bash
uv run harness tools --save
```

The first prints every discovered tool with its mode and the reason. The second also rewrites
[docs/TOOLS.md](docs/TOOLS.md) from the running servers.

## Chat commands

`/thread <id>` switch conversation, `/model <profile>` switch model, `/tools` show tools and
their modes, `/quit` exit. `/memory`, `/forget` and `/why` are placeholders until their phases land.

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

Tests use a fake model, so they need neither Ollama nor network access. They do start the
real memory and docs servers, and stand-in GitHub and Outlook servers, over stdio in a
throwaway folder. The full suite takes about two minutes.

## Secrets policy

- Real keys live only in `.env` (or other ignored files such as `*.key`, `*.pem`, `secrets.*`).
- Only `.env.example`, with empty values, is committed.
- The Obsidian vault (`vault/`), runtime data (`data/`) and your reference documents (`docs/`) are git-ignored.
- Before committing, check with `git status` that no secret file is staged.

## Layout

```
config/        models.yaml, servers.yaml (MCP registry), policy.yaml, prompts/
src/harness/   settings, model factory, registry, policy, graph, nodes/, memory/, docs/, cli
mcp_servers/   custom MCP servers: memory_server.py, docs_server.py
docs/          drop reference files here (git-ignored, except TOOLS.md)
tests/         unit/, integration/, fixtures/
```
