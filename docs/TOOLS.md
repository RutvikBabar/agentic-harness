# Discovered MCP tools

Tool names are introspected at runtime and recorded here, never invented.
Check the live list with `harness doctor`. Policy modes (allow / ask / hidden) are added in Phase 3.

## memory (custom server: `mcp_servers/memory_server.py`)

Introspected over stdio on 2026-12-08. Seven tools, as planned in PLAN.md section 7.4.

| Tool | Arguments | What it does |
|---|---|---|
| `search_notes` | `query`, `type?`, `limit=5` | Keyword search over memory notes. Falls back to all types if the given type has no match. |
| `read_note` | `path` | Full text of one note (vault-relative path). |
| `write_memory` | `title`, `content`, `type=fact`, `tags?`, `source`, `sensitive` | Create a note, or update the one with the same title or near-identical content. |
| `update_note` | `path`, `content` | Replace a note's body; frontmatter kept, `updated` bumped. |
| `append_daily` | `content` | Add a timestamped line to `Daily/YYYY-MM-DD.md`. |
| `list_recent` | `n=10` | Most recently updated memory notes. |
| `archive_note` | `path` | Move a note to `_archive/`. Nothing is deleted. |

## outlook, github, docs

Not enabled yet (Phases 7, 6 and 4). Their tool names will be recorded here when introspected.
