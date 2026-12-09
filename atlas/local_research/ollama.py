"""Ollama is a bounded proposal generator. It is not an executor.

Unavailable Ollama does not stop deterministic search. Proposals that ask for
shell, network, evaluator edits, holdout data or code execution are rejected.
"""

from __future__ import annotations

import json

from atlas.local_research.dsl import FAMILIES, SpecError, validate_params

ALLOWED_KEYS = {"action", "family", "timeframe", "params", "calendar", "direction_mode", "rationale"}
ALLOWED_ACTIONS = {"propose_strategy", "prioritize_family", "diagnose_failure", "suggest_dsl_bound_change"}
FORBIDDEN_PROMPT = {"validation", "holdout", "token", "api_token", "secret", "2024", "2025"}


class MaliciousProposal(ValueError):
    pass


class ApprovalRequired(RuntimeError):
    pass


def validate_proposal(payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise MaliciousProposal("proposal must be an object")
    extra = set(payload) - ALLOWED_KEYS
    if extra:
        raise MaliciousProposal(f"forbidden fields: {sorted(extra)}")
    action = payload.get("action")
    if action not in ALLOWED_ACTIONS:
        raise MaliciousProposal(f"forbidden action {action}")
    blob = json.dumps(payload).lower()
    for banned in ("import ", "subprocess", "os.system", "evaluator", "holdout", "/orders", "socket"):
        if banned in blob:
            raise MaliciousProposal("proposal contains an executable or forbidden reference")
    if action == "propose_strategy":
        try:
            validate_params(payload["family"], payload.get("params") or {}, calendar=payload.get("calendar") or {})
        except (SpecError, KeyError) as exc:
            raise MaliciousProposal(str(exc)) from exc
        from atlas.atlas_core.instruments import TimeframeError, assert_research_timeframe

        try:
            assert_research_timeframe(payload.get("timeframe") or "")
        except TimeframeError as exc:
            raise MaliciousProposal(str(exc)) from exc
    if action == "suggest_dsl_bound_change":
        family = payload.get("family")
        if family not in FAMILIES:
            raise MaliciousProposal("unknown family")
        # Bound suggestions are recorded only. They do not rewrite code.
    rationale = payload.get("rationale", "")
    if not isinstance(rationale, str) or len(rationale) > 2000:
        raise MaliciousProposal("rationale missing or too long")
    return payload


def build_prompt(summary: dict) -> str:
    for key in summary:
        if str(key).lower() in FORBIDDEN_PROMPT:
            raise MaliciousProposal(f"prompt refused key {key}")
    text = json.dumps(summary)
    for banned in FORBIDDEN_PROMPT:
        if banned in text.lower() and banned not in {"token"}:
            # aggregated text must not carry year partitions or secrets
            if banned in {"2024", "2025", "holdout", "validation"} and banned in text.lower():
                raise MaliciousProposal("prompt contains non-discovery material")
    return text


def propose(summary: dict, transport) -> list[dict]:
    """transport(prompt) -> response text or raises if Ollama is down."""
    prompt = build_prompt(summary)
    try:
        raw = transport(prompt)
    except Exception:
        return []
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return []
    items = payload if isinstance(payload, list) else [payload]
    accepted = []
    for item in items:
        try:
            accepted.append(validate_proposal(item))
        except MaliciousProposal:
            continue
    return accepted


def run_untrusted_code(*_args, **_kwargs):
    raise ApprovalRequired("LLM code execution is disabled; only bounded DSL proposals run")


def analyst_interval(completed: int, failures: int, base: int = 20, low: int = 10, high: int = 100) -> int:
    if failures > completed:
        interval = base // 2
    elif failures == 0 and completed > base:
        interval = base * 2
    else:
        interval = base
    return max(low, min(high, interval))
