"""Offline test suite for the Research MCP Server and Client.

Covers both MCP `2026-07-28` (`mode="auto"`, MRTR elicitation, subscriptions,
`ResourceLink`, `ResourceNotFoundError`, SEP-2577 fallbacks, and `/health`) and
legacy pre-2026 push callbacks (`logging`, `sampling`, `roots`).
"""

import asyncio
import contextlib
import io
import json
import socket
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import uvicorn

import server
from client import (
    MAX_ITERATIONS,
    convert_mcp_tools,
    handle_slash_command,
    run_agent,
    serialize_resource_result,
    serialize_tool_result,
)
from mcp import Client, MCPError
from mcp.client.subscriptions import ResourcesListChanged, ResourceUpdated
from mcp.types import (
    CallToolResult,
    CreateMessageResult,
    ElicitResult,
    ListRootsResult,
    PromptReference,
    ResourceLink,
    ResourceTemplateReference,
    Root,
    TextContent,
)


def _make_fake_arxiv_result(paper_id: str, title: str) -> SimpleNamespace:
    """Create a minimal stand-in for an `arxiv.Result` object."""
    return SimpleNamespace(
        title=title,
        authors=[SimpleNamespace(name="Alice")],
        summary="Mocked abstract.",
        pdf_url=f"https://arxiv.org/pdf/{paper_id}",
        published=SimpleNamespace(date=lambda: "2024-01-01"),
        get_short_id=lambda: paper_id,
    )


class _SeededPaperTestCase(unittest.IsolatedAsyncioTestCase):
    """Base test case providing an isolated temp directory seeded with one paper."""

    def setUp(self) -> None:
        """Redirect server storage to a temp directory and seed a sample paper."""
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.paper_dir = Path(self.tmp_dir.name)
        self.orig_paper_dir = server.PAPER_DIR
        server.PAPER_DIR = self.paper_dir

        topic_file = server.get_topic_file("transformers", self.paper_dir)
        server.save_papers(
            topic_file,
            {
                "1706.03762": {
                    "paper_id": "1706.03762",
                    "title": "Attention Is All You Need",
                    "authors": ["Ashish Vaswani", "Noam Shazeer"],
                    "summary": "We propose a new simple network architecture, the Transformer.",
                    "pdf_url": "https://arxiv.org/pdf/1706.03762",
                    "published": "2017-06-12",
                }
            },
        )

    def tearDown(self) -> None:
        """Restore the original `PAPER_DIR` and delete temporary test files."""
        server.PAPER_DIR = self.orig_paper_dir
        self.tmp_dir.cleanup()


class TestMCPModern2026(_SeededPaperTestCase):
    """Verify stateless `2026-07-28` MCP behavior with default `mode='auto'`."""

    async def test_auto_mode_discovery_links_errors_and_mrtr(self) -> None:
        """Verify discovery, ResourceLink, progress, error handling, and all MRTR outcomes."""
        progress_events: list[tuple[float, float | None, str | None]] = []
        elicit_calls = 0
        elicit_response = ElicitResult(action="accept", content={"confirm": False, "reason": "keep"})

        async def on_progress(progress: float, total: float | None, message: str | None) -> None:
            progress_events.append((progress, total, message))

        async def on_elicitation(_ctx, _params) -> ElicitResult:
            nonlocal elicit_calls
            elicit_calls += 1
            return elicit_response

        async with Client(
            server.mcp,
            elicitation_callback=on_elicitation,
        ) as mcp_client:
            self.assertEqual(mcp_client.protocol_version, "2026-07-28")

            tools_res = await mcp_client.list_tools()
            self.assertEqual(
                {t.name for t in tools_res.tools},
                {
                    "search_papers",
                    "extract_info",
                    "list_paper_links",
                    "summarize_saved_paper",
                    "delete_topic_papers",
                    "inspect_workspace_roots",
                },
            )
            openai_tools, registry = convert_mcp_tools(tools_res.tools)
            self.assertIn("read_mcp_resource", {t["function"]["name"] for t in openai_tools})
            self.assertIn("list_paper_links", registry)

            resources_res = await mcp_client.list_resources()
            self.assertEqual(
                {str(r.uri) for r in resources_res.resources},
                {"papers://index", "papers://stats"},
            )
            templates_res = await mcp_client.list_resource_templates()
            self.assertEqual(
                {t.uri_template for t in templates_res.resource_templates},
                {"papers://{paper_id}", "papers://topic/{topic}"},
            )
            prompts_res = await mcp_client.list_prompts()
            self.assertEqual(
                {p.name for p in prompts_res.prompts},
                {"analyze_paper", "compare_papers", "literature_review"},
            )

            # ResourceLink output
            links_res = await mcp_client.call_tool("list_paper_links", {})
            links_text = serialize_tool_result(links_res)
            self.assertIn("ResourceLink", links_text)
            self.assertIn("papers://1706.03762", links_text)

            # SEP-2577 graceful fallbacks on 2026-07-28
            sum_json = json.loads(
                serialize_tool_result(
                    await mcp_client.call_tool("summarize_saved_paper", {"paper_id": "1706.03762"})
                )
            )
            self.assertEqual(sum_json["summary_source"], "stored_abstract_fallback")

            roots_json = json.loads(
                serialize_tool_result(await mcp_client.call_tool("inspect_workspace_roots", {}))
            )
            self.assertFalse(roots_json["supported"])
            self.assertIn("SEP-2577", roots_json["message"])

            # Fewer results than max_results still completes progress at 1/1
            def _yielding_results(_self, _search):
                yield _make_fake_arxiv_result("2401.00001", "Mocked MCP Paper")

            with patch.object(server.arxiv.Client, "results", _yielding_results):
                search_res = await mcp_client.call_tool(
                    "search_papers",
                    {"topic": "mcp agents", "max_results": 5},
                    progress_callback=on_progress,
                )
            search_json = json.loads(serialize_tool_result(search_res))
            self.assertEqual(search_json["total_results"], 1)
            self.assertEqual(progress_events[1][:2], (1, 5))
            self.assertEqual(progress_events[-1][:2], (1, 1))

            # Missing paper/topic resources raise -32602 (ResourceNotFoundError, SEP-2164)
            with self.assertRaises(MCPError) as paper_err:
                await mcp_client.read_resource("papers://does-not-exist")
            self.assertEqual(paper_err.exception.code, -32602)

            with self.assertRaises(MCPError) as topic_err:
                await mcp_client.read_resource("papers://topic/nonexistent_topic")
            self.assertEqual(topic_err.exception.code, -32602)

            # Corrupt file is skipped safely by papers://index
            corrupt_dir = self.paper_dir / "corrupt_topic"
            corrupt_dir.mkdir()
            (corrupt_dir / "papers_info.json").write_text("{not valid json", encoding="utf-8")
            index_data = json.loads(
                serialize_resource_result(await mcp_client.read_resource("papers://index"))
            )
            self.assertIn("transformers", index_data["topics"])
            self.assertNotIn("corrupt_topic", index_data["topics"])

            # Completions (paper_id, comma-separated paper_ids, topic, focus, depth)
            comp_paper = await mcp_client.complete(
                PromptReference(type="ref/prompt", name="analyze_paper"),
                {"name": "paper_id", "value": "1706"},
            )
            self.assertEqual(comp_paper.completion.values, ["1706.03762"])
            comp_pair = await mcp_client.complete(
                PromptReference(type="ref/prompt", name="compare_papers"),
                {"name": "paper_ids", "value": "1706.03762,2401"},
            )
            self.assertEqual(comp_pair.completion.values, ["1706.03762,2401.00001"])
            comp_focus = await mcp_client.complete(
                PromptReference(type="ref/prompt", name="compare_papers"),
                {"name": "focus", "value": "arch"},
            )
            self.assertEqual(comp_focus.completion.values, ["architecture"])
            comp_depth = await mcp_client.complete(
                PromptReference(type="ref/prompt", name="literature_review"),
                {"name": "depth", "value": "comp"},
            )
            self.assertEqual(comp_depth.completion.values, ["comprehensive"])
            comp_topic = await mcp_client.complete(
                ResourceTemplateReference(type="ref/resource", uri="papers://topic/{topic}"),
                {"name": "topic", "value": "mcp"},
            )
            self.assertEqual(comp_topic.completion.values, ["mcp_agents"])

            # MRTR elicitation: missing topic skips client round-trip
            missing_del = json.loads(
                serialize_tool_result(
                    await mcp_client.call_tool("delete_topic_papers", {"topic": "unknown_topic"})
                )
            )
            self.assertFalse(missing_del["deleted"])
            self.assertEqual(elicit_calls, 0)

            # MRTR elicitation: confirm=False keeps topic
            elicit_response = ElicitResult(action="accept", content={"confirm": False, "reason": "keep"})
            kept = json.loads(
                serialize_tool_result(
                    await mcp_client.call_tool("delete_topic_papers", {"topic": "mcp agents"})
                )
            )
            self.assertFalse(kept["deleted"])

            # MRTR elicitation: decline & cancel keep topic
            for action in ("decline", "cancel"):
                elicit_response = ElicitResult(action=action)
                res = json.loads(
                    serialize_tool_result(
                        await mcp_client.call_tool("delete_topic_papers", {"topic": "mcp agents"})
                    )
                )
                self.assertFalse(res["deleted"])
                self.assertIn(action, res["message"])

            # MRTR elicitation: accept + confirm=True deletes topic
            elicit_response = ElicitResult(action="accept", content={"confirm": True, "reason": "done"})
            deleted = json.loads(
                serialize_tool_result(
                    await mcp_client.call_tool("delete_topic_papers", {"topic": "mcp agents"})
                )
            )
            self.assertTrue(deleted["deleted"])

    async def test_subscriptions_receive_resource_updated(self) -> None:
        """Verify `client.listen()` receives update events published by `search_papers`."""
        received: list[object] = []

        async with Client(server.mcp) as mcp_client:
            async with mcp_client.listen(
                resources_list_changed=True,
                resource_subscriptions=["papers://index", "papers://topic/mcp_agents"],
            ) as sub:
                async def collect() -> None:
                    async for event in sub:
                        received.append(event)
                        if any(isinstance(e, ResourceUpdated) for e in received):
                            return

                collector = asyncio.create_task(collect())
                await asyncio.sleep(0)

                fake_result = _make_fake_arxiv_result("2402.00002", "Sub Paper")
                with patch.object(server.arxiv.Client, "results", return_value=[fake_result]):
                    await mcp_client.call_tool("search_papers", {"topic": "mcp agents", "max_results": 1})

                await asyncio.wait_for(collector, timeout=2.0)

        self.assertTrue(
            any(isinstance(e, (ResourceUpdated, ResourcesListChanged)) for e in received)
        )


class TestMCPLegacyCompatibility(_SeededPaperTestCase):
    """Verify backward compatibility with pre-2026 `mode='legacy'` push callbacks."""

    async def test_legacy_logging_sampling_roots_and_elicitation(self) -> None:
        """Ensure logging, sampling, roots, and resolver elicitation work in legacy mode."""
        logs: list[str] = []

        async def on_log(params) -> None:
            logs.append(f"{params.level}:{params.data}")

        async def on_sampling(_ctx, _params) -> CreateMessageResult:
            return CreateMessageResult(
                role="assistant",
                content=TextContent(
                    type="text",
                    text="- Problem: Seq2seq\n- Method: Self-attention\n- Takeaway: Faster training",
                ),
                model="test-model",
                stop_reason="endTurn",
            )

        async def on_elicitation(_ctx, _params) -> ElicitResult:
            return ElicitResult(action="accept", content={"confirm": True, "reason": "cleanup"})

        async def on_roots(_ctx) -> ListRootsResult:
            return ListRootsResult(
                roots=[Root(uri=self.paper_dir.as_uri(), name="test-workspace")]
            )

        async with Client(
            server.mcp,
            mode="legacy",
            logging_callback=on_log,
            sampling_callback=on_sampling,
            elicitation_callback=on_elicitation,
            list_roots_callback=on_roots,
        ) as mcp_client:
            info_json = json.loads(
                serialize_tool_result(
                    await mcp_client.call_tool("extract_info", {"paper_id": "1706.03762"})
                )
            )
            self.assertTrue(info_json["found"])
            self.assertTrue(any("1706.03762" in entry for entry in logs))

            sum_json = json.loads(
                serialize_tool_result(
                    await mcp_client.call_tool("summarize_saved_paper", {"paper_id": "1706.03762"})
                )
            )
            self.assertEqual(sum_json["summary_source"], "mcp_sampling")

            roots_json = json.loads(
                serialize_tool_result(await mcp_client.call_tool("inspect_workspace_roots", {}))
            )
            self.assertTrue(roots_json["supported"])
            self.assertEqual(roots_json["roots"][0]["name"], "test-workspace")

            del_json = json.loads(
                serialize_tool_result(
                    await mcp_client.call_tool("delete_topic_papers", {"topic": "transformers"})
                )
            )
            self.assertTrue(del_json["deleted"])


class TestClientHelpersAndHTTP(_SeededPaperTestCase):
    """Verify client helper serialization, ReAct loop safeguards, and ASGI `/health`."""

    def test_serialize_tool_result_variants(self) -> None:
        """Ensure error payloads and `ResourceLink` blocks serialize cleanly."""
        err = CallToolResult(
            is_error=True,
            content=[TextContent(type="text", text="boom")],
        )
        self.assertTrue(json.loads(serialize_tool_result(err))["error"])

        link = CallToolResult(
            content=[
                ResourceLink(
                    type="resource_link",
                    name="1706.03762",
                    title="Attention",
                    uri="papers://1706.03762",
                )
            ]
        )
        self.assertEqual(
            serialize_tool_result(link),
            "[ResourceLink] 1706.03762 (Attention): papers://1706.03762",
        )

    async def test_run_agent_tool_loop_and_invalid_json(self) -> None:
        """Ensure invalid tool JSON is reported back and valid calls finish synthesis."""
        responses = [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    id="call-1",
                                    function=SimpleNamespace(name="extract_info", arguments="{bad"),
                                ),
                                SimpleNamespace(
                                    id="call-2",
                                    function=SimpleNamespace(
                                        name="extract_info",
                                        arguments=json.dumps({"paper_id": "1706.03762"}),
                                    ),
                                ),
                            ],
                        )
                    )
                ]
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="Found Attention Is All You Need.",
                            tool_calls=None,
                        )
                    )
                ]
            ),
        ]

        class FakeCompletions:
            def __init__(self, items):
                self._items = iter(items)

            async def create(self, **_kwargs):
                return next(self._items)

        fake_llm = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions(responses)))

        async with Client(server.mcp) as mcp_client:
            tools_res = await mcp_client.list_tools()
            openai_tools, registry = convert_mcp_tools(tools_res.tools)
            answer = await run_agent(
                mcp_client=mcp_client,
                tools=openai_tools,
                registry=registry,
                query="Find 1706.03762",
                llm_client=fake_llm,
            )
            self.assertEqual(answer, "Found Attention Is All You Need.")

    async def test_run_agent_respects_max_iterations(self) -> None:
        """Ensure runaway tool-call loops stop at `MAX_ITERATIONS`."""
        class LoopingCompletions:
            async def create(self, **_kwargs):
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content=None,
                                tool_calls=[
                                    SimpleNamespace(
                                        id="call-loop",
                                        function=SimpleNamespace(name="extract_info", arguments='{"paper_id":"x"}'),
                                    )
                                ],
                            )
                        )
                    ]
                )

        fake_llm = SimpleNamespace(chat=SimpleNamespace(completions=LoopingCompletions()))
        async with Client(server.mcp) as mcp_client:
            tools_res = await mcp_client.list_tools()
            openai_tools, registry = convert_mcp_tools(tools_res.tools)
            with self.assertRaisesRegex(RuntimeError, str(MAX_ITERATIONS)):
                await run_agent(
                    mcp_client=mcp_client,
                    tools=openai_tools,
                    registry=registry,
                    query="loop forever",
                    llm_client=fake_llm,
                )

    async def test_slash_command_validation(self) -> None:
        """Ensure `/complete` and `/prompt` reject malformed arguments cleanly."""
        async with Client(server.mcp) as mcp_client:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                handled_complete = await handle_slash_command(
                    mcp_client, [], {}, "/complete bogus ref arg=pre"
                )
                handled_prompt = await handle_slash_command(
                    mcp_client, [], {}, "/prompt analyze_paper missing_equals"
                )
            output = buf.getvalue()
            self.assertTrue(handled_complete)
            self.assertTrue(handled_prompt)
            self.assertIn("Invalid completion kind", output)
            self.assertIn("Expected key=value", output)

    async def test_streamable_http_health_route(self) -> None:
        """Invoke the stateless Streamable HTTP ASGI app directly to verify `/health`."""
        app = server.mcp.streamable_http_app(stateless_http=True)
        messages: list[dict[str, object]] = []

        async def receive() -> dict[str, object]:
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message: dict[str, object]) -> None:
            messages.append(message)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/health",
            "raw_path": b"/health",
            "query_string": b"",
            "headers": [],
            "server": ("127.0.0.1", 8000),
            "client": ("127.0.0.1", 50000),
        }
        await app(scope, receive, send)
        start = next(m for m in messages if m["type"] == "http.response.start")
        body = b"".join(m.get("body", b"") for m in messages if m["type"] == "http.response.body")
        self.assertEqual(start["status"], 200)
        payload = json.loads(body.decode("utf-8"))
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["server"], "research")

    async def test_streamable_http_mcp_round_trip(self) -> None:
        """Start the stateless Streamable HTTP server and verify real `/mcp` JSON-RPC calls."""
        app = server.mcp.streamable_http_app(stateless_http=True)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]

        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
        http_server = uvicorn.Server(config)
        serve_task = asyncio.create_task(http_server.serve())
        try:
            while not http_server.started:
                if serve_task.done():
                    await serve_task
                await asyncio.sleep(0.02)

            async with Client(f"http://127.0.0.1:{port}/mcp") as mcp_client:
                self.assertEqual(mcp_client.protocol_version, "2026-07-28")
                tools_res = await mcp_client.list_tools()
                self.assertIn("search_papers", {t.name for t in tools_res.tools})

                info_json = json.loads(
                    serialize_tool_result(
                        await mcp_client.call_tool("extract_info", {"paper_id": "1706.03762"})
                    )
                )
                self.assertTrue(info_json["found"])
                self.assertEqual(info_json["paper"]["title"], "Attention Is All You Need")

                paper_json = json.loads(
                    serialize_resource_result(await mcp_client.read_resource("papers://1706.03762"))
                )
                self.assertEqual(paper_json["paper_id"], "1706.03762")
        finally:
            http_server.should_exit = True
            await serve_task


if __name__ == "__main__":
    unittest.main()
