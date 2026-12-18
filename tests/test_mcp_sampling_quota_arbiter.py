"""Unit tests for mcp-sampling-quota-arbiter."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from mcp_sampling_quota_arbiter import (
    SamplingArbiterError,
    SamplingLedger,
    SamplingPolicy,
    arbitrate_sampling_request,
)
from mcp_sampling_quota_arbiter.cli import main as cli_main


def _sample_req(max_tokens: int = 500, model: str = "gemini-2.5-flash", temp: float = 0.3, ctx: str = "thisServer") -> dict:
    return {
        "jsonrpc": "2.0",
        "id": 9,
        "method": "sampling/createMessage",
        "params": {
            "messages": [{"role": "user", "content": {"type": "text", "text": "Summarize incident logs."}}],
            "modelPreferences": {"hints": [{"name": model}], "costPriority": 0.7},
            "temperature": temp,
            "maxTokens": max_tokens,
            "includeContext": ctx,
        },
    }


class TestMcpSamplingQuotaArbiter(unittest.TestCase):
    def test_allows_valid_sampling_callback_and_tracks_ledger(self) -> None:
        ledger = SamplingLedger()
        dec = arbitrate_sampling_request(_sample_req(), ledger=ledger, session_id="s1", recursion_depth=1)
        self.assertTrue(dec.allowed)
        self.assertEqual(dec.selected_model, "gemini-2.5-flash")
        self.assertEqual(ledger.usage("s1")["calls"], 1)

    def test_blocks_recursion_depth_and_all_servers_context(self) -> None:
        dec = arbitrate_sampling_request(_sample_req(ctx="allServers"), recursion_depth=3)
        self.assertFalse(dec.allowed)
        codes = {v.code for v in dec.violations}
        self.assertIn("RECURSION_DEPTH_EXCEEDED", codes)
        self.assertIn("INCLUDE_CONTEXT_BLOCKED", codes)

    def test_blocks_unapproved_model_and_bad_temperature(self) -> None:
        dec = arbitrate_sampling_request(_sample_req(model="unapproved-llm", temp=1.7))
        self.assertFalse(dec.allowed)
        codes = {v.code for v in dec.violations}
        self.assertIn("MODEL_HINT_NOT_ALLOWED", codes)
        self.assertIn("TEMPERATURE_OUT_OF_BOUNDS", codes)

    def test_enforces_session_token_and_usd_budget(self) -> None:
        policy = SamplingPolicy(session_token_limit=1200, session_budget_usd=0.001, max_tokens_per_request=1000)
        ledger = SamplingLedger()
        first = arbitrate_sampling_request(_sample_req(max_tokens=800), policy=policy, ledger=ledger, session_id="s2")
        self.assertTrue(first.allowed)
        second = arbitrate_sampling_request(_sample_req(max_tokens=800), policy=policy, ledger=ledger, session_id="s2")
        self.assertFalse(second.allowed)
        self.assertIn("SESSION_TOKEN_QUOTA_EXCEEDED", {v.code for v in second.violations})

    def test_rejects_malformed_requests(self) -> None:
        with self.assertRaises(SamplingArbiterError):
            arbitrate_sampling_request({"method": "tools/list", "params": {}})
        with self.assertRaises(SamplingArbiterError):
            arbitrate_sampling_request({"messages": [], "maxTokens": 100})

    def test_cli_demo_and_input(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--demo"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["demo"])
        self.assertTrue(parsed["results"][0]["decision"]["allowed"])
        self.assertFalse(parsed["results"][1]["decision"]["allowed"])

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sampling.json"
            p.write_text(json.dumps(_sample_req()), encoding="utf-8")
            out = io.StringIO()
            with redirect_stdout(out):
                rc2 = cli_main(["--input", str(p)])
            self.assertEqual(rc2, 0)
            self.assertTrue(json.loads(out.getvalue())["allowed"])
