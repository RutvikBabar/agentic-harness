# MCP servers

Custom MCP servers live here.

- `memory_server.py`: long-term memory in an Obsidian vault (Phase 2). Logic is in `src/harness/memory/`.
- `docs_server.py`: search and read the files in `docs/` (Phase 4). Logic is in `src/harness/docs/`.

Rule for stdio servers on Windows: load every native library before `mcp.run()`, and give any
subprocess `stdin=subprocess.DEVNULL`. Both otherwise block on the server's stdin pipe.
