# MCP Sampling Quota Arbiter ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="MCP Sampling Quota Arbiter Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/mcp-sampling-quota-arbiter/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/mcp-sampling-quota-arbiter?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/mcp-sampling-quota-arbiter/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**MCP Sampling Quota Arbiter** is a production-ready developer tool and connector: Enforces token, USD cost, model-preference allowlists, temperature bounds, and recursion-depth quotas on MCP sampling/createMessage callbacks.

---

## 🚀 Problem Statement

MCP sampling/createMessage lets connected servers ask the host LLM client to run completions on their behalf; without strict quota arbitration, buggy or adversarial servers can trigger recursive sampling loops, blow token/USD budgets, or steer requests to unapproved expensive models.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    CB["sampling/createMessage"] --> Parse["Token & Context Estimator"]
    Parse --> Model["Model Allowlist & Temp Gate"]
    Parse --> Rec["Recursion Depth Arbiter"]
    Model --> Ledger["Session Token/USD Ledger"]
    Rec --> Ledger
    Ledger --> Out["SamplingDecision (Allow/Deny)"]
```

---

## 📊 Performance Benchmarks

| Metric | Unchecked Callback | Flat maxTokens Cap | MCP Sampling Quota Arbiter | Improvement |
|---|---|---|---|---|
| Recursive Loop Risk | Unbounded depth | Unbounded depth | Hard depth & session cap | **Stops callback loops** |
| Cost Overrun Control | None | Output tokens only | Input+output USD ledger | **Exact spend governance** |
| Model Hint Steering | Any hint accepted | Ignored | Allowlist + priority check | **Zero unauthorized models** |

---

## 🛠️ Installation & Quickstart

```bash
pip install mcp_sampling_quota_arbiter
```

### Python API

```python
from mcp_sampling_quota_arbiter import (
    SamplingLedger,
    SamplingPolicy,
    arbitrate_sampling_request,
)

policy = SamplingPolicy(
    allowed_models=("claude-3-5-haiku", "gemini-2.5-flash"),
    max_tokens_per_request=2048,
    max_recursion_depth=2,
    session_budget_usd=0.25,
)
ledger = SamplingLedger()
req = {
    "jsonrpc": "2.0",
    "id": 42,
    "method": "sampling/createMessage",
    "params": {
        "messages": [{"role": "user", "content": {"type": "text", "text": "Summarize diff in 3 bullets."}}],
        "modelPreferences": {"hints": [{"name": "gemini-2.5-flash"}], "costPriority": 0.8},
        "temperature": 0.2,
        "maxTokens": 512,
        "includeContext": "thisServer",
    },
}
decision = arbitrate_sampling_request(req, policy=policy, ledger=ledger, session_id="sess-1", recursion_depth=1)
print(decision.allowed, decision.selected_model, round(decision.estimated_cost_usd, 6))
```

### CLI Usage

```bash
mcp-sampling-quota-arbiter --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
