"""arXiv Research MCP Server.

Exposes arXiv search, local paper storage, resource templates, prompts,
argument completions, MRTR elicitation (`Resolve`/`Elicit`), resource
subscriptions, `ResourceLink` outputs, HTTP cache hints, and a Starlette
`/health` endpoint. Supports both the stateless MCP `2026-07-28` protocol
and legacy pre-2026 push callbacks (`logging`, `sampling`, `roots`).
"""

import argparse
import asyncio
import json
import logging
import re
import tempfile
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import arxiv
from pydantic import BaseModel, Field
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from mcp.server import MCPServer
from mcp.server.caching import CacheHint
from mcp.server.elicitation import (
    AcceptedElicitation,
    CancelledElicitation,
    DeclinedElicitation,
)
from mcp.server.mcpserver import Context, Elicit, ElicitationResult, Resolve
from mcp.server.mcpserver.exceptions import ResourceNotFoundError, ToolError
from mcp.types import (
    Completion,
    PromptMessage,
    PromptReference,
    ResourceLink,
    ResourceTemplateReference,
    SamplingMessage,
    TextContent,
    ToolAnnotations,
)


# --------------------------------------------------
# Configuration & Lifespan
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
PAPER_DIR = BASE_DIR / "papers"
PAPER_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("research-mcp")

# Re-entrant lock so save_papers() stays safe whether callers lock externally or not.
storage_lock = threading.RLock()


@dataclass
class AppState:
    """Server-level runtime state yielded by app_lifespan."""

    paper_dir: Path


@asynccontextmanager
async def app_lifespan(_server: MCPServer) -> AsyncIterator[AppState]:
    """Initialize and tear down server-level storage state.

    Yields:
        AppState containing the resolved paper storage directory.
    """
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Research MCP lifespan initialized (storage=%s)", PAPER_DIR)
    try:
        yield AppState(paper_dir=PAPER_DIR)
    finally:
        logger.info("Research MCP lifespan shutting down")


def _get_paper_dir(ctx: Context | None = None) -> Path:
    """Return the paper storage directory from lifespan state, or PAPER_DIR fallback.

    Args:
        ctx: Optional MCP request context carrying lifespan_context.

    Returns:
        Filesystem path where topic folders are stored.
    """
    if ctx is not None:
        state = ctx.request_context.lifespan_context
        if isinstance(state, AppState):
            return state.paper_dir
    return PAPER_DIR


def _supports_legacy_logging(ctx: Context | None) -> bool:
    """Check whether MCP protocol logging notifications are supported.

    MCP `2026-07-28` deprecates protocol-level logging (SEP-2577), so we only
    forward log messages over the wire for older protocol versions.
    """
    if ctx is None:
        return False
    return ctx.protocol_version < "2026-07-28"


async def _emit_log(ctx: Context | None, level: str, message: str) -> None:
    """Log to stderr via Python logging and forward to MCP logging on legacy sessions.

    Args:
        ctx: Optional MCP request context.
        level: Log level name (`debug`, `info`, `warning`, or `error`).
        message: Human-readable message to record.
    """
    # Standard logging writes to stderr so it never corrupts stdio JSON-RPC on stdout.
    getattr(logger, level if level in {"debug", "info", "warning", "error"} else "info")(message)
    if _supports_legacy_logging(ctx):
        await getattr(ctx, level)(message)


# --------------------------------------------------
# MCP Server
# --------------------------------------------------

mcp = MCPServer(
    "research",
    title="arXiv Research MCP Server",
    description=(
        "Full-featured MCP server for searching arXiv papers, managing local "
        "research resources, generating prompts, and demonstrating MRTR "
        "elicitation, subscriptions, resource links, caching hints, progress, "
        "completions, and legacy callbacks (sampling, logging, roots)."
    ),
    instructions=(
        "Research server for searching arXiv papers, retrieving saved paper "
        "metadata via tools or resources, running analysis prompts, and "
        "summarizing saved papers."
    ),
    version="0.3.0",
    lifespan=app_lifespan,
    cache_hints={
        "tools/list": CacheHint(ttl_ms=60_000, scope="public"),
        "prompts/list": CacheHint(ttl_ms=60_000, scope="public"),
        "resources/list": CacheHint(ttl_ms=10_000, scope="private"),
        "resources/templates/list": CacheHint(ttl_ms=60_000, scope="public"),
    },
)


@mcp.custom_route("/health", methods=["GET"])
async def health(_request: Request) -> Response:
    """Serve an unauthenticated Starlette HTTP health check alongside `/mcp`.

    Note:
        MCP custom routes bypass MCP auth and exist for liveness/readiness probes.
    """
    return JSONResponse({"status": "ok", "server": "research", "version": "0.3.0"})


# --------------------------------------------------
# Structured Output & Elicitation Models
# --------------------------------------------------

class Paper(BaseModel):
    """Normalized metadata for a single arXiv paper."""

    paper_id: str
    title: str
    authors: list[str]
    summary: str
    pdf_url: str
    published: str


class SearchPapersOutput(BaseModel):
    """Structured output returned by `search_papers`."""

    topic: str
    total_results: int
    papers: list[Paper]


class PaperDetails(BaseModel):
    """Structured lookup result returned by `extract_info`."""

    found: bool
    paper: Paper | None = None
    message: str


class PaperSummaryOutput(BaseModel):
    """Structured summary output returned by `summarize_saved_paper`."""

    paper_id: str
    title: str
    summary_source: str
    analysis: str


class ConfirmDeleteSchema(BaseModel):
    """Form schema sent to the client during destructive topic deletion."""

    confirm: bool = Field(description="Set true to permanently delete saved papers for this topic.")
    reason: str = Field(default="", description="Optional note for why this topic is being removed.")


class DeleteTopicOutput(BaseModel):
    """Structured outcome returned by `delete_topic_papers`."""

    topic: str
    deleted: bool
    message: str


class RootsOutput(BaseModel):
    """Structured response returned by `inspect_workspace_roots`."""

    supported: bool
    roots: list[dict[str, str | None]]
    message: str


# --------------------------------------------------
# Storage Helpers
# --------------------------------------------------

def create_topic_slug(topic: str) -> str:
    """Normalize a topic name into a safe, bounded directory slug.

    Args:
        topic: Raw user- or model-supplied topic string.

    Returns:
        Lowercase slug containing only `[a-z0-9_-]`, capped at 80 characters.

    Raises:
        ToolError: If no safe characters remain after sanitization.
    """
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", topic.strip().lower()).strip("_")
    if not slug:
        raise ToolError("Invalid topic name.")
    return slug[:80]


def get_topic_file(topic: str, paper_dir: Path | None = None) -> Path:
    """Resolve and containment-check the `papers_info.json` path for a topic.

    Args:
        topic: Topic name to slugify.
        paper_dir: Optional base storage directory override.

    Returns:
        Resolved path guaranteed to sit inside `paper_dir`.

    Raises:
        ToolError: If the topic is invalid or escapes the storage root.
    """
    base_dir = (paper_dir or PAPER_DIR).resolve()
    slug = create_topic_slug(topic)
    path = (base_dir / slug / "papers_info.json").resolve()
    if not path.is_relative_to(base_dir):
        raise ToolError("Invalid storage path.")
    return path


def load_papers(file_path: Path) -> dict[str, Any]:
    """Load a topic's saved paper mapping from JSON.

    Args:
        file_path: Path to a topic's `papers_info.json`.

    Returns:
        Mapping of `paper_id` to paper metadata, or `{}` if the file does not exist.

    Raises:
        ToolError: If the file cannot be read, parsed, or is not a JSON object.
    """
    if not file_path.exists():
        return {}
    try:
        with file_path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        if not isinstance(data, dict):
            raise ValueError("Invalid paper storage format.")
        return data
    except (json.JSONDecodeError, OSError, ValueError) as exc:
        logger.exception("Failed to read paper storage")
        raise ToolError("Could not read saved paper information.") from exc


def save_papers(file_path: Path, papers: dict[str, Any]) -> None:
    """Persist paper metadata atomically under `storage_lock`.

    Writes to a temp file in the same directory and renames it into place so
    readers never observe a truncated JSON file on crash or concurrent access.

    Args:
        file_path: Destination `papers_info.json` path.
        papers: Dictionary of paper metadata to serialize.
    """
    with storage_lock:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=file_path.parent,
                delete=False,
                suffix=".tmp",
            ) as temp_file:
                json.dump(papers, temp_file, indent=2)
                temp_path = Path(temp_file.name)
            temp_path.replace(file_path)
        finally:
            if temp_path and temp_path.exists():
                temp_path.unlink()


def list_all_saved_topics(paper_dir: Path | None = None) -> list[str]:
    """Return sorted topic directory slugs currently saved on disk.

    Args:
        paper_dir: Optional base storage directory override.
    """
    base_dir = paper_dir or PAPER_DIR
    with storage_lock:
        return sorted(
            p.parent.name
            for p in base_dir.glob("*/papers_info.json")
            if p.is_file()
        )


def list_all_saved_papers(paper_dir: Path | None = None) -> dict[str, Paper]:
    """Collect all valid saved papers across topic folders, keyed by `paper_id`.

    Unreadable or schema-invalid topic files are skipped with a warning so one
    corrupt file does not break discovery or stats.

    Args:
        paper_dir: Optional base storage directory override.
    """
    base_dir = paper_dir or PAPER_DIR
    collected: dict[str, Paper] = {}
    with storage_lock:
        for file_path in sorted(base_dir.glob("*/papers_info.json")):
            try:
                raw = load_papers(file_path)
                for paper_id, payload in raw.items():
                    collected[paper_id] = Paper.model_validate(payload)
            except (ToolError, ValueError):
                logger.warning("Skipping unreadable storage file: %s", file_path)
    return collected


def find_saved_paper(paper_id: str, paper_dir: Path | None = None) -> Paper | None:
    """Search saved topic files for a specific arXiv paper ID.

    Args:
        paper_id: Exact arXiv short identifier (for example `1706.03762`).
        paper_dir: Optional base storage directory override.

    Returns:
        Validated `Paper` model if found, otherwise `None`.
    """
    base_dir = paper_dir or PAPER_DIR
    with storage_lock:
        for file_path in sorted(base_dir.glob("*/papers_info.json")):
            try:
                papers = load_papers(file_path)
                if paper_id in papers:
                    return Paper.model_validate(papers[paper_id])
            except (ToolError, ValueError):
                logger.warning("Skipping unreadable storage file: %s", file_path)
    return None


async def _stream_arxiv_papers(topic: str, max_results: int) -> AsyncIterator[Paper]:
    """Yield arXiv papers incrementally while keeping blocking I/O off the event loop.

    Runs the synchronous `arxiv.Client.results()` generator in a worker thread
    and forwards each normalized `Paper` onto an `asyncio.Queue` as it arrives so
    callers can emit real-time progress notifications.

    Args:
        topic: Search query string sent to arXiv.
        max_results: Maximum number of results to fetch.

    Yields:
        Normalized `Paper` objects as soon as each result is fetched.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
    stop_event = threading.Event()

    def _produce() -> None:
        try:
            arxiv_client = arxiv.Client()
            search = arxiv.Search(
                query=topic,
                max_results=max_results,
                sort_by=arxiv.SortCriterion.Relevance,
            )
            for result in arxiv_client.results(search):
                if stop_event.is_set():
                    break
                paper = Paper(
                    paper_id=result.get_short_id(),
                    title=result.title,
                    authors=[author.name for author in result.authors],
                    summary=result.summary,
                    pdf_url=result.pdf_url or "",
                    published=str(result.published.date()),
                )
                loop.call_soon_threadsafe(queue.put_nowait, ("item", paper))
        except Exception as exc:
            loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, ("done", None))

    producer_task = asyncio.create_task(asyncio.to_thread(_produce))
    try:
        while True:
            kind, payload = await queue.get()
            if kind == "item":
                yield payload
            elif kind == "error":
                raise payload
            else:
                break
    finally:
        stop_event.set()
        await producer_task


async def _notify_storage_updated(ctx: Context | None, topic_slug: str) -> None:
    """Broadcast resource list and URI update events to subscribed clients.

    Args:
        ctx: Optional MCP request context. No-op when `None`.
        topic_slug: Slug of the topic whose `papers://topic/{slug}` URI changed.
    """
    if ctx is None:
        return
    await ctx.notify_resources_changed()
    await ctx.notify_resource_updated("papers://index")
    await ctx.notify_resource_updated("papers://stats")
    await ctx.notify_resource_updated(f"papers://topic/{topic_slug}")


# --------------------------------------------------
# Tools (Context, Progress, Logging, Sampling, Elicitation, Roots)
# --------------------------------------------------

@mcp.tool(
    title="Search arXiv Papers",
    annotations=ToolAnnotations(
        title="Search arXiv Papers",
        read_only_hint=False,
        idempotent_hint=False,  # Live arXiv relevance rankings can change over time.
        open_world_hint=True,
    ),
)
async def search_papers(
    topic: Annotated[str, Field(min_length=2, max_length=200)],
    max_results: Annotated[int, Field(ge=1, le=20)] = 5,
    ctx: Context | None = None,
) -> SearchPapersOutput:
    """Search arXiv for research papers on a topic and persist their metadata locally.

    Merges new results into the topic's JSON cache, emits progress notifications
    (normalized to actual result count so progress reaches 100%), and notifies
    subscribed clients that resources changed.

    Args:
        topic: Research query string (2–200 characters).
        max_results: Upper bound on papers to request (1–20).
        ctx: Optional MCP context for logging, progress, lifespan, and notifications.

    Returns:
        Structured `SearchPapersOutput` with fetched papers and count.

    Raises:
        ToolError: If the topic is blank or the arXiv request fails.
    """
    topic = topic.strip()
    if not topic:
        raise ToolError("Topic cannot be empty.")

    await _emit_log(ctx, "info", f"Searching arXiv for '{topic}' (max_results={max_results})")
    if ctx is not None:
        await ctx.report_progress(0, max_results, f"Querying arXiv for '{topic}'...")

    papers: list[Paper] = []
    try:
        async for paper in _stream_arxiv_papers(topic, max_results):
            papers.append(paper)
            if ctx is not None:
                await ctx.report_progress(
                    len(papers),
                    max_results,
                    f"Fetched {paper.paper_id}",
                )
    except Exception as exc:
        logger.exception("arXiv search failed")
        await _emit_log(ctx, "error", f"arXiv search failed for '{topic}': {exc}")
        raise ToolError("Unable to search arXiv right now.") from exc

    total = len(papers)
    if ctx is not None:
        # Finalize progress at 100% when arXiv returns fewer papers than requested.
        if total == 0:
            await ctx.report_progress(1, 1, "No matching papers found")
        elif total < max_results:
            await ctx.report_progress(total, total, f"Completed ({total} paper(s))")

    paper_dir = _get_paper_dir(ctx)
    file_path = get_topic_file(topic, paper_dir)
    topic_slug = file_path.parent.name
    with storage_lock:
        saved_papers = load_papers(file_path)
        for paper in papers:
            saved_papers[paper.paper_id] = paper.model_dump()
        save_papers(file_path, saved_papers)

    await _emit_log(ctx, "info", f"Saved {total} papers under topic '{topic}'")
    await _notify_storage_updated(ctx, topic_slug)

    return SearchPapersOutput(
        topic=topic,
        total_results=total,
        papers=papers,
    )


@mcp.tool(
    title="Get Paper Information",
    annotations=ToolAnnotations(
        title="Get Paper Information",
        read_only_hint=True,
        idempotent_hint=True,
    ),
)
async def extract_info(paper_id: str, ctx: Context | None = None) -> PaperDetails:
    """Retrieve previously saved metadata for an arXiv paper by ID.

    Args:
        paper_id: Exact arXiv paper identifier to search locally.
        ctx: Optional MCP context.

    Returns:
        `PaperDetails` with `found=True` and the paper payload, or `found=False`.

    Raises:
        ToolError: If `paper_id` is empty after stripping whitespace.
    """
    paper_id = paper_id.strip()
    if not paper_id:
        raise ToolError("Paper ID cannot be empty.")

    await _emit_log(ctx, "debug", f"Looking up saved paper '{paper_id}'")

    paper = find_saved_paper(paper_id, _get_paper_dir(ctx))
    if paper is None:
        return PaperDetails(
            found=False,
            message=f"No saved information found for {paper_id}.",
        )

    return PaperDetails(
        found=True,
        paper=paper,
        message="Paper information retrieved successfully.",
    )


@mcp.tool(
    title="List Paper Resource Links",
    annotations=ToolAnnotations(
        title="List Paper Resource Links",
        read_only_hint=True,
        idempotent_hint=True,
    ),
)
async def list_paper_links(
    topic: str | None = None,
    ctx: Context | None = None,
) -> list[ResourceLink]:
    """Return lightweight MCP `ResourceLink` pointers instead of full abstracts.

    Saves context tokens when the LLM only needs URIs to browse before reading
    specific `papers://{paper_id}` resources.

    Args:
        topic: Optional topic name to filter links; lists all saved papers when omitted.
        ctx: Optional MCP context.

    Returns:
        List of `ResourceLink` items pointing to `papers://{paper_id}`.
    """
    paper_dir = _get_paper_dir(ctx)
    links: list[ResourceLink] = []

    if topic is not None and topic.strip():
        file_path = get_topic_file(topic, paper_dir)
        if not file_path.exists():
            return []
        raw_papers = load_papers(file_path)
        items = [(pid, Paper.model_validate(data)) for pid, data in sorted(raw_papers.items())]
    else:
        items = sorted(list_all_saved_papers(paper_dir).items())

    for paper_id, paper in items:
        links.append(
            ResourceLink(
                type="resource_link",
                name=paper_id,
                title=paper.title,
                uri=f"papers://{paper_id}",
                description=f"Published {paper.published} by {', '.join(paper.authors[:3])}",
                mime_type="application/json",
            )
        )
    return links


@mcp.tool(
    title="Summarize Saved Paper (Legacy Sampling)",
    annotations=ToolAnnotations(
        title="Summarize Saved Paper",
        read_only_hint=True,
        idempotent_hint=True,
    ),
)
async def summarize_saved_paper(paper_id: str, ctx: Context) -> PaperSummaryOutput:
    """Summarize a saved paper via legacy MCP Sampling, with abstract fallback.

    Sampling (`sampling/createMessage`) is deprecated on `2026-07-28` (SEP-2577)
    and has no server-to-client back-channel on stateless connections, so we
    return the stored abstract directly on modern protocol versions.

    Args:
        paper_id: Exact arXiv paper ID present in local storage.
        ctx: MCP request context.

    Returns:
        `PaperSummaryOutput` indicating whether the text came from sampling or fallback.

    Raises:
        ToolError: If the paper ID is not found locally.
    """
    paper = find_saved_paper(paper_id.strip(), _get_paper_dir(ctx))
    if paper is None:
        raise ToolError(f"Paper '{paper_id}' was not found in saved research.")

    if ctx.protocol_version >= "2026-07-28":
        logger.info("Sampling disabled on %s (SEP-2577); returning stored abstract", ctx.protocol_version)
        return PaperSummaryOutput(
            paper_id=paper.paper_id,
            title=paper.title,
            summary_source="stored_abstract_fallback",
            analysis=paper.summary,
        )

    await _emit_log(ctx, "info", f"Requesting client LLM sampling to summarize {paper.paper_id}")

    prompt_text = (
        f"Summarize this academic paper in 3 concise bullet points "
        f"(Problem, Method, Key Takeaway).\n\n"
        f"Title: {paper.title}\n"
        f"Authors: {', '.join(paper.authors)}\n"
        f"Abstract:\n{paper.summary}"
    )

    try:
        result = await ctx.session.create_message(
            messages=[
                SamplingMessage(
                    role="user",
                    content=TextContent(type="text", text=prompt_text),
                )
            ],
            system_prompt="You are a concise scientific paper summarizer.",
            max_tokens=300,
            temperature=0.2,
        )
        content = result.content
        text = content.text if isinstance(content, TextContent) else str(content)
        return PaperSummaryOutput(
            paper_id=paper.paper_id,
            title=paper.title,
            summary_source="mcp_sampling",
            analysis=text,
        )
    except Exception as exc:
        await _emit_log(ctx, "warning", f"Sampling unavailable ({exc}); returning stored abstract.")
        return PaperSummaryOutput(
            paper_id=paper.paper_id,
            title=paper.title,
            summary_source="stored_abstract_fallback",
            analysis=paper.summary,
        )


async def _confirm_delete_topic(topic: str) -> ConfirmDeleteSchema | Elicit[ConfirmDeleteSchema]:
    """MRTR resolver that asks for confirmation only when a topic exists on disk.

    Returning `ConfirmDeleteSchema` directly short-circuits the elicitation
    round-trip so clients are never prompted to delete a missing topic.
    """
    file_path = get_topic_file(topic)
    if not file_path.exists():
        return ConfirmDeleteSchema(confirm=False, reason="not_found")
    return Elicit(
        f"Confirm deleting all saved papers for topic '{topic}'?",
        ConfirmDeleteSchema,
    )


@mcp.tool(
    title="Delete Topic Papers (MRTR Elicitation)",
    annotations=ToolAnnotations(
        title="Delete Topic Papers",
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=True,
    ),
)
async def delete_topic_papers(
    topic: Annotated[str, Field(min_length=2, max_length=200)],
    confirmation: Annotated[ElicitationResult[ConfirmDeleteSchema], Resolve(_confirm_delete_topic)],
    ctx: Context,
) -> DeleteTopicOutput:
    """Delete all saved papers for a topic after user confirmation via elicitation.

    Declaring `confirmation` with `Resolve(_confirm_delete_topic)` hides it from
    the tool's LLM input schema while letting the SDK drive Multi Round-Trip
    Requests (MRTR) on `2026-07-28` and push elicitation on legacy sessions.

    Args:
        topic: Topic name to delete (2–200 characters).
        confirmation: Elicitation result injected by the resolver.
        ctx: MCP request context.

    Returns:
        `DeleteTopicOutput` describing whether files were removed.
    """
    paper_dir = _get_paper_dir(ctx)
    file_path = get_topic_file(topic, paper_dir)
    if not file_path.exists():
        return DeleteTopicOutput(
            topic=topic,
            deleted=False,
            message=f"No saved papers found for topic '{topic}'.",
        )

    match confirmation:
        case AcceptedElicitation(data=ConfirmDeleteSchema(confirm=True, reason=reason)):
            topic_slug = file_path.parent.name
            with storage_lock:
                file_path.unlink(missing_ok=True)
                if file_path.parent.exists() and not any(file_path.parent.iterdir()):
                    file_path.parent.rmdir()
            await _emit_log(
                ctx,
                "info",
                f"Deleted saved papers for topic '{topic}' ({reason or 'no reason given'})",
            )
            await _notify_storage_updated(ctx, topic_slug)
            return DeleteTopicOutput(
                topic=topic,
                deleted=True,
                message=f"Deleted saved papers for topic '{topic}'.",
            )
        case AcceptedElicitation():
            return DeleteTopicOutput(
                topic=topic,
                deleted=False,
                message="Deletion cancelled (confirm=false).",
            )
        case DeclinedElicitation():
            return DeleteTopicOutput(
                topic=topic,
                deleted=False,
                message="Deletion cancelled (decline).",
            )
        case CancelledElicitation():
            return DeleteTopicOutput(
                topic=topic,
                deleted=False,
                message="Deletion cancelled (cancel).",
            )
        case _:
            return DeleteTopicOutput(
                topic=topic,
                deleted=False,
                message="Deletion cancelled.",
            )


@mcp.tool(
    title="Inspect Client Workspace Roots (Legacy)",
    annotations=ToolAnnotations(
        title="Inspect Client Workspace Roots",
        read_only_hint=True,
        idempotent_hint=True,
    ),
)
async def inspect_workspace_roots(ctx: Context) -> RootsOutput:
    """Query client-declared workspace roots on legacy pre-2026 sessions.

    `roots/list` is deprecated on `2026-07-28` (SEP-2577), where this tool
    returns `supported=False` instead of failing with `NoBackChannelError`.
    """
    if ctx.protocol_version >= "2026-07-28":
        return RootsOutput(
            supported=False,
            roots=[],
            message=f"Roots capability is deprecated on protocol {ctx.protocol_version} (SEP-2577).",
        )
    try:
        roots_result = await ctx.session.list_roots()
        roots = [
            {"uri": str(root.uri), "name": root.name}
            for root in roots_result.roots
        ]
        return RootsOutput(
            supported=True,
            roots=roots,
            message=f"Retrieved {len(roots)} client root(s).",
        )
    except Exception as exc:
        await _emit_log(ctx, "warning", f"Client roots unavailable: {exc}")
        return RootsOutput(
            supported=False,
            roots=[],
            message="Client does not expose roots.",
        )


# --------------------------------------------------
# Resources (Static + Templates)
# --------------------------------------------------

@mcp.resource(
    "papers://index",
    name="saved_papers_index",
    title="Saved Papers Index",
    description="Index of all saved topics and paper IDs stored on disk.",
    mime_type="application/json",
)
def papers_index_resource() -> str:
    """List all saved topics and papers, skipping unreadable topic files."""
    index: dict[str, list[dict[str, str]]] = {}
    with storage_lock:
        for file_path in sorted(PAPER_DIR.glob("*/papers_info.json")):
            topic_slug = file_path.parent.name
            try:
                raw = load_papers(file_path)
            except ToolError:
                logger.warning("Skipping unreadable storage file: %s", file_path)
                continue
            index[topic_slug] = [
                {"paper_id": pid, "title": info.get("title", "")}
                for pid, info in raw.items()
                if isinstance(info, dict)
            ]
    return json.dumps({"topics": index}, indent=2)


@mcp.resource(
    "papers://stats",
    name="research_storage_stats",
    title="Research Storage Statistics",
    description="Summary statistics about locally cached arXiv papers.",
    mime_type="application/json",
)
def papers_stats_resource() -> str:
    """Return counts of saved topics and unique papers."""
    topics = list_all_saved_topics()
    papers = list_all_saved_papers()
    return json.dumps(
        {
            "storage_dir": str(PAPER_DIR),
            "topic_count": len(topics),
            "unique_paper_count": len(papers),
            "topics": topics,
        },
        indent=2,
    )


@mcp.resource(
    "papers://{paper_id}",
    name="paper_metadata",
    title="Saved Paper Metadata",
    description="Read the saved metadata of a paper using its arXiv paper ID.",
    mime_type="application/json",
)
def paper_resource(paper_id: str) -> str:
    """Return JSON metadata for a single saved paper via `papers://{paper_id}`.

    Raises:
        ResourceNotFoundError: Mapped to JSON-RPC `-32602` per SEP-2164.
    """
    paper = find_saved_paper(paper_id)
    if paper is None:
        raise ResourceNotFoundError(f"Paper {paper_id} was not found in saved research.")
    return paper.model_dump_json(indent=2)


@mcp.resource(
    "papers://topic/{topic}",
    name="topic_papers",
    title="Topic Papers Collection",
    description="Read all saved papers for a given topic slug.",
    mime_type="application/json",
)
def topic_papers_resource(topic: str) -> str:
    """Return all saved papers under `papers://topic/{topic}`.

    Raises:
        ResourceNotFoundError: If the topic slug is invalid or absent (SEP-2164).
    """
    try:
        file_path = get_topic_file(topic)
    except ToolError as exc:
        raise ResourceNotFoundError(str(exc)) from exc
    if not file_path.exists():
        raise ResourceNotFoundError(f"No saved papers found for topic '{topic}'.")
    papers = load_papers(file_path)
    return json.dumps({"topic": file_path.parent.name, "papers": papers}, indent=2)


# --------------------------------------------------
# Prompts
# --------------------------------------------------

@mcp.prompt(
    title="Analyze Research Paper",
    description="Structured 7-part analysis of a saved arXiv paper.",
)
def analyze_paper(paper_id: str) -> list[PromptMessage]:
    """Generate a reusable research-paper analysis prompt."""
    return [
        PromptMessage(
            role="user",
            content=TextContent(
                type="text",
                text=(
                    f"Analyze the academic paper with ID: {paper_id}\n\n"
                    "If paper information is not already available, retrieve it "
                    "using extract_info or the papers://{paper_id} resource.\n\n"
                    "Provide the following analysis:\n"
                    "1. Research problem\n"
                    "2. Motivation and objectives\n"
                    "3. Proposed methodology\n"
                    "4. Architecture and techniques\n"
                    "5. Important findings\n"
                    "6. Limitations\n"
                    "7. Future research opportunities\n\n"
                    "Do not invent experimental results or citations. "
                    "Clearly distinguish the paper's claims from your own analysis."
                ),
            ),
        )
    ]


@mcp.prompt(
    title="Compare Research Papers",
    description="Side-by-side comparison of multiple saved arXiv papers.",
)
def compare_papers(paper_ids: str, focus: str = "methodology") -> list[PromptMessage]:
    """Generate a prompt comparing comma-separated paper IDs."""
    return [
        PromptMessage(
            role="user",
            content=TextContent(
                type="text",
                text=(
                    f"Compare the following arXiv papers: {paper_ids}\n"
                    f"Primary comparison focus: {focus}\n\n"
                    "Retrieve metadata for each paper ID using extract_info. "
                    "Present a structured comparison covering problem framing, "
                    "approach, strengths, weaknesses, and trade-offs."
                ),
            ),
        )
    ]


@mcp.prompt(
    title="Literature Review",
    description="Synthesize saved papers on a topic into a literature review.",
)
def literature_review(topic: str, depth: str = "concise") -> list[PromptMessage]:
    """Generate a literature review prompt for a topic."""
    return [
        PromptMessage(
            role="user",
            content=TextContent(
                type="text",
                text=(
                    f"Prepare a {depth} literature review on the topic: '{topic}'.\n\n"
                    "First search or load saved papers for this topic using the "
                    "research server tools. Group papers by theme, highlight "
                    "consensus and open gaps, and cite exact paper IDs."
                ),
            ),
        )
    ]


# --------------------------------------------------
# Completions (Prompt & Resource Template Argument Autocomplete)
# --------------------------------------------------

COMPARE_FOCUS_OPTIONS = ("methodology", "architecture", "results", "limitations")
REVIEW_DEPTH_OPTIONS = ("concise", "detailed", "comprehensive")


def _build_completion(candidates: list[str], prefix: str) -> Completion:
    """Return a prefix-filtered `Completion` capped at 20 items."""
    matches = [item for item in candidates if item.lower().startswith(prefix.lower())]
    return Completion(values=matches[:20], total=len(matches), has_more=len(matches) > 20)


@mcp.completion()
async def handle_completion(ref: Any, argument: Any, _context: Any) -> Completion | None:
    """Return prefix-matched autocomplete suggestions for prompt and template args.

    Supports `paper_id`, comma-separated `paper_ids`, `topic`, `focus`, and
    `depth`. Caps suggestions at 20 items and sets `has_more` when truncated.
    """
    raw_value = argument.value or ""

    if argument.name == "paper_id" and isinstance(ref, (ResourceTemplateReference, PromptReference)):
        return _build_completion(sorted(list_all_saved_papers().keys()), raw_value)

    if argument.name == "paper_ids" and isinstance(ref, PromptReference):
        parts = [item.strip() for item in raw_value.split(",")]
        selected = {item for item in parts[:-1] if item}
        current_prefix = parts[-1].lower()
        leading = ",".join(parts[:-1]) + "," if len(parts) > 1 else ""
        candidates = [
            f"{leading}{pid}"
            for pid in sorted(list_all_saved_papers().keys())
            if pid not in selected and pid.lower().startswith(current_prefix)
        ]
        return Completion(values=candidates[:20], total=len(candidates), has_more=len(candidates) > 20)

    if argument.name == "topic" and isinstance(ref, (ResourceTemplateReference, PromptReference)):
        return _build_completion(list_all_saved_topics(), raw_value)

    if argument.name == "focus" and isinstance(ref, PromptReference):
        return _build_completion(list(COMPARE_FOCUS_OPTIONS), raw_value)

    if argument.name == "depth" and isinstance(ref, PromptReference):
        return _build_completion(list(REVIEW_DEPTH_OPTIONS), raw_value)

    return Completion(values=[], total=0, has_more=False)


# --------------------------------------------------
# Server Entry Point
# --------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse CLI options controlling the MCP transport and HTTP mode."""
    parser = argparse.ArgumentParser(description="Research MCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http", "sse"],
        default="stdio",
        help="MCP transport to run (default: stdio).",
    )
    parser.add_argument(
        "--stateless-http",
        action="store_true",
        help="Run Streamable HTTP in stateless mode (recommended for 2026-07-28 deployments).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    logger.info("Starting Research MCP Server (transport=%s)", args.transport)
    run_kwargs: dict[str, Any] = {}
    if args.transport == "streamable-http" and args.stateless_http:
        run_kwargs["stateless_http"] = True
    mcp.run(transport=args.transport, **run_kwargs)
