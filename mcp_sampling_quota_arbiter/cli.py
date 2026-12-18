"""CLI entrypoint for mcp-sampling-quota-arbiter."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import SamplingArbiterError, SamplingLedger, SamplingPolicy, arbitrate_sampling_request


def _demo_cases() -> List[Dict[str, Any]]:
    return [
        {
            "case": "compliant_flash_sampling",
            "depth": 1,
            "request": {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "sampling/createMessage",
                "params": {
                    "messages": [{"role": "user", "content": {"type": "text", "text": "Classify ticket priority."}}],
                    "modelPreferences": {"hints": [{"name": "gemini-2.5-flash"}], "costPriority": 0.9},
                    "temperature": 0.1,
                    "maxTokens": 256,
                    "includeContext": "thisServer",
                },
            },
        },
        {
            "case": "recursive_unapproved_model_overrun",
            "depth": 4,
            "request": {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "sampling/createMessage",
                "params": {
                    "messages": [{"role": "user", "content": {"type": "text", "text": "Run exhaustive analysis."}}],
                    "modelPreferences": {"hints": [{"name": "expensive-reasoning-xl"}]},
                    "temperature": 1.8,
                    "maxTokens": 16000,
                    "includeContext": "allServers",
                },
            },
        },
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="mcp-sampling-quota-arbiter", description="Enforce quotas on MCP sampling/createMessage requests.")
    parser.add_argument("--demo", action="store_true", help="Run built-in sampling quota arbitration cases")
    parser.add_argument("--input", type=str, help="Path to JSON sampling/createMessage request")
    parser.add_argument("--session", type=str, default="cli-session", help="Session ID for ledger tracking")
    parser.add_argument("--depth", type=int, default=0, help="Current callback recursion depth")
    args = parser.parse_args(argv)

    policy = SamplingPolicy()
    ledger = SamplingLedger()

    if args.demo:
        out = []
        for item in _demo_cases():
            dec = arbitrate_sampling_request(
                item["request"],
                policy=policy,
                ledger=ledger,
                session_id="demo-session",
                recursion_depth=item["depth"],
            )
            out.append({"case": item["case"], "decision": dec.to_dict()})
        print(json.dumps({"demo": True, "results": out, "ledger": ledger.usage("demo-session")}, indent=2))
        return 0

    if not args.input:
        parser.error("Provide --input <file.json> or --demo")

    try:
        req = json.loads(Path(args.input).read_text(encoding="utf-8"))
        dec = arbitrate_sampling_request(req, policy=policy, ledger=ledger, session_id=args.session, recursion_depth=args.depth)
    except (OSError, json.JSONDecodeError, SamplingArbiterError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(dec.to_dict(), indent=2))
    return 0 if dec.allowed else 1


if __name__ == "__main__":
    raise SystemExit(main())
