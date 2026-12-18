"""Core quota arbiter for MCP sampling/createMessage callbacks."""
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_PRICING: Dict[str, Tuple[float, float]] = {
    # (input_usd_per_1m_tokens, output_usd_per_1m_tokens)
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "claude-3-5-haiku": (0.80, 4.00),
    "claude-3-7-sonnet": (3.00, 15.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}


class SamplingArbiterError(ValueError):
    """Raised when a sampling/createMessage request is structurally malformed."""


@dataclass(frozen=True)
class ModelPricing:
    """Per-1M-token USD pricing for a model."""

    input_per_1m: float
    output_per_1m: float


@dataclass(frozen=True)
class SamplingPolicy:
    """Quota and safety policy for MCP sampling/createMessage callbacks."""

    allowed_models: Tuple[str, ...] = ("gemini-2.5-flash", "claude-3-5-haiku", "gpt-4o-mini")
    default_model: str = "gemini-2.5-flash"
    max_tokens_per_request: int = 4096
    max_input_tokens: int = 32000
    session_token_limit: int = 64000
    max_cost_usd_per_request: float = 0.10
    session_budget_usd: float = 0.50
    min_temperature: float = 0.0
    max_temperature: float = 1.0
    max_recursion_depth: int = 2
    allowed_include_context: Tuple[str, ...] = ("none", "thisServer")
    pricing_table: Tuple[Tuple[str, float, float], ...] = tuple(
        (k, v[0], v[1]) for k, v in DEFAULT_PRICING.items()
    )

    def get_pricing(self, model: str) -> ModelPricing:
        for name, inp, outp in self.pricing_table:
            if name == model:
                return ModelPricing(inp, outp)
        return ModelPricing(1.50, 6.00)


@dataclass(frozen=True)
class SamplingViolation:
    """Policy violation detected during sampling arbitration."""

    code: str
    severity: str
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return {"code": self.code, "severity": self.severity, "message": self.message}


@dataclass(frozen=True)
class SamplingDecision:
    """Result of arbitrating an MCP sampling/createMessage request."""

    allowed: bool
    session_id: str
    selected_model: str
    estimated_input_tokens: int
    requested_max_tokens: int
    estimated_cost_usd: float
    recursion_depth: int
    violations: Tuple[SamplingViolation, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allowed": self.allowed,
            "session_id": self.session_id,
            "selected_model": self.selected_model,
            "estimated_input_tokens": self.estimated_input_tokens,
            "requested_max_tokens": self.requested_max_tokens,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "recursion_depth": self.recursion_depth,
            "violations": [v.to_dict() for v in self.violations],
        }


@dataclass
class _SessionUsage:
    tokens: int = 0
    cost_usd: float = 0.0
    calls: int = 0


class SamplingLedger:
    """In-memory token and USD spend tracker per MCP session."""

    def __init__(self) -> None:
        self._sessions: Dict[str, _SessionUsage] = {}

    def usage(self, session_id: str) -> Dict[str, Any]:
        u = self._sessions.get(session_id, _SessionUsage())
        return {"tokens": u.tokens, "cost_usd": round(u.cost_usd, 6), "calls": u.calls}

    def record(self, session_id: str, tokens: int, cost_usd: float) -> None:
        u = self._sessions.setdefault(session_id, _SessionUsage())
        u.tokens += max(0, tokens)
        u.cost_usd += max(0.0, cost_usd)
        u.calls += 1


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def _extract_content_tokens(messages: Any, system_prompt: Optional[str]) -> int:
    if not isinstance(messages, list) or not messages:
        raise SamplingArbiterError("'params.messages' must be a non-empty list.")
    total = _estimate_tokens(system_prompt or "")
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict) or msg.get("role") not in ("user", "assistant"):
            raise SamplingArbiterError(f"Message at index {idx} must have role 'user' or 'assistant'.")
        content = msg.get("content")
        if isinstance(content, str):
            total += _estimate_tokens(content) + 4
        elif isinstance(content, dict):
            ctype = content.get("type")
            if ctype == "text":
                total += _estimate_tokens(str(content.get("text", ""))) + 4
            elif ctype == "image":
                total += 258
            elif ctype == "audio":
                total += 400
            else:
                raise SamplingArbiterError(f"Unsupported content type {ctype!r} in message {idx}.")
        else:
            raise SamplingArbiterError(f"Message {idx} content must be a dict or string.")
    return total


def arbitrate_sampling_request(
    request: Dict[str, Any],
    policy: Optional[SamplingPolicy] = None,
    ledger: Optional[SamplingLedger] = None,
    session_id: str = "default",
    recursion_depth: Optional[int] = None,
    commit_on_allow: bool = True,
) -> SamplingDecision:
    """Validate and enforce quotas on an MCP sampling/createMessage callback."""
    pol = policy or SamplingPolicy()
    if not isinstance(request, dict):
        raise SamplingArbiterError("Sampling request must be a JSON object.")

    if "method" in request:
        if request.get("method") != "sampling/createMessage":
            raise SamplingArbiterError(f"Expected method 'sampling/createMessage', got {request.get('method')!r}.")
        params = request.get("params")
        if not isinstance(params, dict):
            raise SamplingArbiterError("'params' must be a JSON object.")
    else:
        params = request

    meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
    depth = recursion_depth if recursion_depth is not None else int(meta.get("recursionDepth", 0))
    violations: List[SamplingViolation] = []

    if depth < 0:
        raise SamplingArbiterError("recursion_depth cannot be negative.")
    if depth > pol.max_recursion_depth:
        violations.append(SamplingViolation(
            code="RECURSION_DEPTH_EXCEEDED",
            severity="critical",
            message=f"Sampling recursion depth {depth} exceeds max_recursion_depth={pol.max_recursion_depth}.",
        ))

    include_ctx = str(params.get("includeContext", "none"))
    if include_ctx not in pol.allowed_include_context:
        violations.append(SamplingViolation(
            code="INCLUDE_CONTEXT_BLOCKED",
            severity="high",
            message=f"includeContext={include_ctx!r} is outside allowed {pol.allowed_include_context}.",
        ))

    max_tokens = params.get("maxTokens")
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0:
        raise SamplingArbiterError("'maxTokens' must be a positive integer.")
    if max_tokens > pol.max_tokens_per_request:
        violations.append(SamplingViolation(
            code="MAX_TOKENS_EXCEEDED",
            severity="high",
            message=f"maxTokens={max_tokens} exceeds limit {pol.max_tokens_per_request}.",
        ))

    temperature = params.get("temperature")
    if temperature is not None:
        if not isinstance(temperature, (int, float)) or isinstance(temperature, bool):
            raise SamplingArbiterError("'temperature' must be numeric.")
        if temperature < pol.min_temperature or temperature > pol.max_temperature:
            violations.append(SamplingViolation(
                code="TEMPERATURE_OUT_OF_BOUNDS",
                severity="medium",
                message=f"temperature={temperature} outside [{pol.min_temperature}, {pol.max_temperature}].",
            ))

    prefs = params.get("modelPreferences") or {}
    if not isinstance(prefs, dict):
        raise SamplingArbiterError("'modelPreferences' must be an object.")
    for prio_key in ("costPriority", "speedPriority", "intelligencePriority"):
        if prio_key in prefs:
            pval = prefs[prio_key]
            if not isinstance(pval, (int, float)) or isinstance(pval, bool) or not (0.0 <= float(pval) <= 1.0):
                violations.append(SamplingViolation(
                    code="INVALID_PRIORITY_WEIGHT",
                    severity="medium",
                    message=f"{prio_key} must be in [0.0, 1.0].",
                ))

    selected_model = pol.default_model
    hints = prefs.get("hints") or []
    if hints:
        if not isinstance(hints, list):
            raise SamplingArbiterError("'modelPreferences.hints' must be a list.")
        hint_names = [str(h.get("name", "")) for h in hints if isinstance(h, dict) and h.get("name")]
        matched = [m for m in hint_names if m in pol.allowed_models]
        if matched:
            selected_model = matched[0]
        elif hint_names:
            violations.append(SamplingViolation(
                code="MODEL_HINT_NOT_ALLOWED",
                severity="high",
                message=f"Requested model hints {hint_names} are not in allowlist {pol.allowed_models}.",
            ))

    sys_prompt = params.get("systemPrompt")
    if sys_prompt is not None and not isinstance(sys_prompt, str):
        raise SamplingArbiterError("'systemPrompt' must be a string.")
    input_tokens = _extract_content_tokens(params.get("messages"), sys_prompt)
    if input_tokens > pol.max_input_tokens:
        violations.append(SamplingViolation(
            code="INPUT_TOKENS_EXCEEDED",
            severity="high",
            message=f"Estimated input tokens {input_tokens} exceeds limit {pol.max_input_tokens}.",
        ))

    pricing = pol.get_pricing(selected_model)
    est_cost = (input_tokens * pricing.input_per_1m + max_tokens * pricing.output_per_1m) / 1_000_000.0
    if est_cost > pol.max_cost_usd_per_request:
        violations.append(SamplingViolation(
            code="REQUEST_COST_EXCEEDED",
            severity="high",
            message=f"Estimated cost ${est_cost:.4f} exceeds per-request cap ${pol.max_cost_usd_per_request:.4f}.",
        ))

    total_req_tokens = input_tokens + max_tokens
    if ledger is not None:
        used = ledger.usage(session_id)
        if used["tokens"] + total_req_tokens > pol.session_token_limit:
            violations.append(SamplingViolation(
                code="SESSION_TOKEN_QUOTA_EXCEEDED",
                severity="critical",
                message=f"Session token quota exhausted ({used['tokens']} + {total_req_tokens} > {pol.session_token_limit}).",
            ))
        if used["cost_usd"] + est_cost > pol.session_budget_usd:
            violations.append(SamplingViolation(
                code="SESSION_BUDGET_EXCEEDED",
                severity="critical",
                message=f"Session USD budget exhausted (${used['cost_usd']:.4f} + ${est_cost:.4f} > ${pol.session_budget_usd:.4f}).",
            ))

    allowed = len(violations) == 0
    if allowed and commit_on_allow and ledger is not None:
        ledger.record(session_id, total_req_tokens, est_cost)

    return SamplingDecision(
        allowed=allowed,
        session_id=session_id,
        selected_model=selected_model,
        estimated_input_tokens=input_tokens,
        requested_max_tokens=max_tokens,
        estimated_cost_usd=est_cost,
        recursion_depth=depth,
        violations=tuple(violations),
    )
