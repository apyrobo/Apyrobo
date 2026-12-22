# Claude Desktop bundle (.mcpb)

This folder builds `apyrobo.mcpb`, a one-click Claude Desktop extension that
runs `apyrobo mcp`. A user opens the file, fills in the settings and Claude
Desktop starts the server; no config file to edit.

- `manifest.json`: the bundle (MCPB manifest 0.4, server type `uv`, macOS and
  Windows) and its settings: robot URI (default `mock://turtlebot4`), max
  speed, no-go zones, policy file, confirm moves (off by default), stop a move
  that drives into a zone (`--check-zones-during-move`, off by default), audit
  log.
- `src/server.py`: turns those settings into `apyrobo mcp` flags and runs the
  server. Empty settings are dropped; several no-go zones are separated by `;`.
- `pyproject.toml`: the bundle's only dependency, `apyrobo`. Claude Desktop
  installs it with `uv`. Until a release with `apyrobo mcp` is on PyPI it is
  pinned to a commit on `main`; a git dependency in an MCPB bundle is not
  covered by the MCPB docs, so try the packed file before attaching it to a
  release.

`--confirm-moves` asks through MCP elicitation, which Claude Desktop is not
confirmed to support (see `docs/mcp.md`). With it on and no elicitation,
every move is refused, so the bundle ships with it off.

## Build and check

Run the server the way Claude Desktop will (needs `uv`):

```bash
uv run --directory packaging/mcpb src/server.py
```

It waits for MCP messages on stdin. `tests/test_mcpb_bundle.py` checks the
manifest and the settings-to-flags mapping.

Pack the bundle (needs Node.js):

```bash
npx @anthropic-ai/mcpb validate packaging/mcpb/manifest.json
npx @anthropic-ai/mcpb pack packaging/mcpb apyrobo.mcpb
```

`.mcpbignore` keeps Python bytecode out of the bundle: running the tests
imports `src/server.py` and leaves a `__pycache__` folder next to it.

Nothing publishes the file yet; it is attached to a GitHub release by hand.
