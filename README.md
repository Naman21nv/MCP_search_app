# arXiv Research MCP Project

Hands-on Model Context Protocol (MCP) project built with **`mcp>=2.3.0`** (supporting both the **2026-07-28 stateless protocol** and pre-2026 legacy compatibility).

## Quickstart

Create a `.env` file with your OpenRouter credentials:

```env
OPENROUTER_API_KEY=your_key_here
OPENROUTER_MODEL=openai/gpt-4o-mini
```

### Run locally over stdio (`2026-07-28` auto mode)

```bash
uv run python client.py
```

### Run with legacy pre-2026 handshake (for deprecated SEP-2577 push callbacks)

```bash
uv run python client.py --legacy
```

### Run over Streamable HTTP (stateless mode + `/health`)

```bash
# Terminal 1: start server
uv run python server.py --transport streamable-http --stateless-http

# Terminal 2: connect client
uv run python client.py --url http://127.0.0.1:8000/mcp
```

### Run tests

```bash
uv run python -m unittest discover -s tests -v
```

## Client Slash Commands

- `/help` — Show available commands
- `/tools` — List discovered MCP tools
- `/resources` — List static resources and URI templates
- `/read <uri>` — Read an MCP resource (e.g. `papers://index`)
- `/watch <uri> [seconds]` — Subscribe to live updates via `subscriptions/listen` (`2026-07-28`)
- `/prompts` — List discovered prompts
- `/prompt <name> [key=value ...]` — Fetch a server prompt and run it with the agent
- `/complete <prompt|resource> <ref> <arg>=<prefix>` — Test argument autocomplete

## MCP Coverage Matrix

| Feature | Status | Location / Notes |
| :--- | :--- | :--- |
| Tools + Pydantic structured output | Implemented | [server.py](server.py) (`search_papers`, `extract_info`, etc.) |
| ToolAnnotations (`read_only`, `destructive`, `idempotent`, `open_world`) | Implemented | [server.py](server.py) |
| Static Resources & URI Templates | Implemented | `papers://index`, `papers://stats`, `papers://{paper_id}`, `papers://topic/{topic}` |
| `ResourceNotFoundError` (SEP-2164 / `-32602`) | Implemented | `paper_resource`, `topic_papers_resource` |
| `ResourceLink` content blocks | Implemented | `list_paper_links` + `serialize_tool_result` in [client.py](client.py) |
| Prompts & Argument Completions | Implemented | `analyze_paper`, `compare_papers`, `literature_review`, `handle_completion` |
| Stateless `2026-07-28` (`mode="auto"`, `stateless_http=True`) | Implemented | Default in [client.py](client.py), `--stateless-http` in [server.py](server.py) |
| MRTR Elicitation (`Resolve` / `Elicit`) | Implemented | `delete_topic_papers` (works on both `2026-07-28` and legacy) |
| Subscriptions (`subscriptions/listen`) | Implemented | `notify_resource_updated` + `/watch` (`client.listen()`) |
| Cache Hints & Lifespan State | Implemented | `cache_hints` and `AppState` in [server.py](server.py) |
| Custom HTTP Route (`/health`) | Implemented | `@mcp.custom_route("/health")` in [server.py](server.py) |
| Progress Notifications | Implemented | `search_papers` progress reporting |
| Legacy Logging, Sampling, Roots (SEP-2577 deprecated) | Implemented (legacy only) | Run client with `--legacy`; graceful fallbacks on `2026-07-28` |
| OAuth 2.1 / `TokenVerifier` | Not yet | Recommended next step for public HTTP deployments |
| URL-mode Elicitation (`ctx.elicit_url`) | Not yet | Recommended next step for out-of-band auth flows |
| Tasks Extension (long-running background jobs) | Not yet | Recommended next step for async paper PDF parsing |
| `ServerMiddleware` & `icons` metadata | Not yet | Optional polish |

## Repository Notes

- `agent.py` and `nativetoolcall.ipynb` are earlier pre-MCP standalone tool-calling examples kept for reference. They do not share `server.py`'s slug sanitization or atomic writes.
- `src/mcp_pratice/__init__.py` is the initial `uv` package scaffold and is not used by `server.py` or `client.py`.
