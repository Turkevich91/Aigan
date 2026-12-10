"""Primary conversation budget regressions using the SDK with an in-memory model and tool."""
import asyncio
from contextlib import ExitStack
import json
import unittest
from unittest.mock import AsyncMock, patch

from tests.support import configure_test_environment
configure_test_environment()
import main
from agents import function_tool
from agents.mcp import MCPServerStdio, MCPUtil
from mcp.types import CallToolResult, TextContent, Tool
from tests.test_agent_capabilities import ScriptedModel


class ConversationBudgetTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.patches = ExitStack()
        self.addCleanup(self.patches.close)
        self.searches = []
        self.tool_waiting = asyncio.Event()
        self.tool_cancelled = asyncio.Event()
        self.offered_tools = []
        self.evidence = "Synthetic gauge reading: 37 units."

        @function_tool
        async def search_web(query: str) -> str:
            """Return one synthetic observation."""
            self.searches.append(query)
            if query == "unfinished":
                self.tool_waiting.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    self.tool_cancelled.set()
            return self.evidence

        self.patches.enter_context(patch.object(main, "tool_allowed", return_value=False))
        self.patches.enter_context(patch.object(main, "reminder_agent_tools", return_value=[search_web]))
        self.patches.enter_context(patch.object(main, "SYSTEM_LOG", None))
        self.patches.enter_context(patch.object(main, "MODEL_TELEMETRY", None))

    def use_model(self, steps, *, stall_final=False):
        model = ScriptedModel(steps)
        respond = model.get_response

        async def get_response(*args, **kwargs):
            tools = kwargs["tools"] if "tools" in kwargs else args[3]
            self.offered_tools.append([tool.name for tool in tools])
            if stall_final and not tools:
                await asyncio.Event().wait()
            return await respond(*args, **kwargs)

        self.patches.enter_context(patch.object(model, "get_response", side_effect=get_response))
        self.patches.enter_context(patch.object(main, "configured_agents_model", return_value=model))
        return model

    def searches_for(self, queries):
        return [("search_web", {"query": query}) for query in queries]

    def run_reply(self, request="Summarize the synthetic measurements in English."):
        return main.run_conversation_reply(request, main.run_agent(request))

    async def test_normal_reply_on_twelfth_turn(self):
        queries = [f"sample {i}" for i in range(11)]
        self.use_model([*self.searches_for(queries), "All samples checked."])
        self.assertEqual(await self.run_reply(), "All samples checked.")
        self.assertEqual(queries, self.searches)
        self.assertEqual([["search_web"]] * 12, self.offered_tools)

    async def test_exhaustion_uses_completed_results_and_no_more_tools(self):
        queries = [f"sample {i}" for i in range(12)]
        cases = [
            ("Як змінився розклад вигаданого музею?",
             "За синтетичним розкладом музей відкривається о десятій замість дев'ятої.",
             "Музей змінив години роботи."),
            ("When was the synthetic study conducted? Reply in English.",
             "The synthetic study took place in 2018.",
             "The study was done in 2018."),
        ]
        for request, evidence, partial in cases:
            with self.subTest(partial=partial):
                self.searches.clear()
                self.offered_tools.clear()
                self.evidence = evidence
                model = self.use_model([*self.searches_for(queries), partial])
                self.assertEqual(partial, await self.run_reply(request))
                self.assertEqual(queries, self.searches)
                self.assertEqual([["search_web"]] * 12 + [[]], self.offered_tools)
                sources = json.loads(model.inputs[-1][0]["content"])["sources"]
                self.assertEqual([{"tool": "search_web", "text": evidence}], sources)

    async def test_mcp_text_result_becomes_evidence_and_wrapped_error_stays_a_failure(self):
        error = "Search failed: network_error"
        server = MCPServerStdio(name="synthetic", params={"command": "unused"})
        schema = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}
        search = MCPUtil.to_function_tool(Tool(name="search_web", inputSchema=schema), server, False)
        replies = [CallToolResult(content=[TextContent(type="text", text=text)]) for text in (self.evidence, error)]
        model = self.use_model([*self.searches_for(["sample", "offline"]), "Partial measurement: 37 units."])
        provenance = main.new_outbound_provenance(chat_id=-1001, route="normal")
        request = "Summarize the synthetic measurements in English."
        with patch.object(server, "call_tool", new=AsyncMock(side_effect=replies)) as call, \
                patch.object(main, "reminder_agent_tools", return_value=[search]), \
                patch.object(main, "CONVERSATION_MAX_TURNS", 2):
            result = await main.run_conversation_reply(request, main.run_agent(request, outbound_provenance=provenance))
        self.assertIn("37 units", result)
        self.assertEqual(2, call.await_count)
        self.assertEqual([["search_web"], ["search_web"], []], self.offered_tools)
        sources = json.loads(model.inputs[-1][0]["content"])["sources"]
        self.assertEqual([{"tool": "search_web", "text": self.evidence}], sources)
        self.assertEqual(["ok", "network_error"], [item.result_status for item in provenance.tools])

    async def test_work_deadline_keeps_completed_evidence_and_cancels_running_tool(self):
        queries = ["completed", "unfinished"]
        model = self.use_model([*self.searches_for(queries), "Partial measurement: 37 units."])
        with patch.object(main, "CONVERSATION_WORK_SECONDS", 0.25):
            reply = await asyncio.wait_for(self.run_reply(), timeout=5)
        self.assertIn("37 units", reply)
        self.assertIn(self.evidence, str(model.inputs[-1]))
        self.assertTrue(self.tool_cancelled.is_set())
        self.assertEqual(queries, self.searches)
        self.assertEqual([["search_web"], ["search_web"], []], self.offered_tools)

    async def test_finalization_cannot_execute_another_tool(self):
        queries = [f"sample {i}" for i in range(12)]
        self.use_model(self.searches_for([*queries, "unexpected extra execution"]))
        reply = await self.run_reply()
        self.assertIn("step limit", reply.lower())
        self.assertLess(len(reply), 500)
        self.assertNotIn("unexpected extra execution", reply)
        self.assertEqual(queries, self.searches)
        self.assertEqual([["search_web"]] * 12 + [[]], self.offered_tools)

    async def test_finalization_timeout_returns_short_reply_without_replaying_work(self):
        queries = [f"sample {i}" for i in range(12)]
        self.use_model(self.searches_for(queries), stall_final=True)
        with patch.object(main, "CONVERSATION_FINAL_SECONDS", 0.1):
            reply = await asyncio.wait_for(self.run_reply(), timeout=5)
        self.assertIn("step limit", reply.lower())
        self.assertLess(len(reply), 500)
        self.assertEqual(queries, self.searches)
        self.assertEqual([["search_web"]] * 12 + [[]], self.offered_tools)

    async def test_external_cancellation_propagates_without_finalization(self):
        queries = ["completed", "unfinished"]
        self.use_model(self.searches_for(queries))
        task = asyncio.create_task(self.run_reply())
        try:
            await asyncio.wait_for(self.tool_waiting.wait(), timeout=3)
        finally:
            task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(self.tool_cancelled.is_set())
        self.assertEqual(queries, self.searches)
        self.assertEqual([["search_web"], ["search_web"]], self.offered_tools)

    async def test_timeout_without_completed_work_skips_final_model_call(self):
        self.use_model(self.searches_for(["unfinished"]))
        with patch.object(main, "CONVERSATION_WORK_SECONDS", 0.25):
            reply = await asyncio.wait_for(self.run_reply(), timeout=5)
        self.assertIn("time limit", reply.lower())
        self.assertLess(len(reply), 500)
        self.assertTrue(self.tool_cancelled.is_set())
        self.assertEqual([["search_web"]], self.offered_tools)
        self.assertNotIn(self.evidence, reply)

    async def test_unconfirmed_mutation_is_never_replayed_or_reported_as_success(self):
        attempts = []

        @function_tool
        async def create_living_reminder() -> str:
            """Simulate an action waiting for confirmation."""
            attempts.append("attempt")
            await asyncio.Event().wait()
            return "unreachable"

        search = main.reminder_agent_tools()[0]
        self.patches.enter_context(patch.object(main, "reminder_agent_tools",
                                                return_value=[search, create_living_reminder]))
        self.use_model([*self.searches_for(["completed"]), ("create_living_reminder", {})])
        with patch.object(main, "CONVERSATION_WORK_SECONDS", 0.25):
            reply = await asyncio.wait_for(self.run_reply(), timeout=5)
        self.assertIn("time limit", reply.lower())
        self.assertIn("check the reminder list", reply.lower())
        self.assertNotIn("reminder created", reply.lower())
        self.assertLess(len(reply), 500)
        self.assertEqual(["attempt"], attempts)
        self.assertEqual(2, len(self.offered_tools))
