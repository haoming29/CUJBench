"""System prompts for CUJBench baselines.

Design principles:
- All three conditions (agent-full, agent-browser-only, baseline-retrieval) share the
  same system prompt and task framing. The only controlled variable is which tools the
  agent can call.
- No distractor hints in prompts — distinguishing noise from signal is part of the task.
- No tool list in the system prompt — smolagents injects tool schemas separately via the
  function-calling interface; listing them here is redundant and leaks evidence structure.
- Alert context (severity, title, description, time) is injected from alert.json into the
  task prompt for all conditions, with scenario_id stripped to avoid leaking the fault name.
"""

# ── Shared system prompt ──────────────────────────────────────────────────────
# Used by agent-full and agent-browser-only. baseline-retrieval uses a trimmed
# version (no step-budget or tool-loop instructions).

_SYSTEM_BASE = """\
You are an expert site reliability engineer on-call for an e-commerce platform built \
on the OpenTelemetry Demo.

The application consists of the following microservices: frontend, checkout, \
payment, cart, product-catalog, currency, email, shipping, quote, \
and infrastructure components: flagd, frontend-proxy, load-generator. \
In traces and logs these services appear under their short names (e.g. "checkout", \
"payment", "cart") — use these short names when filtering by service.\
"""

_SYSTEM_AGENT_SUFFIX = """

Investigate the reported failure systematically: start with observable evidence, \
then trace toward the root cause. \
When you have identified the root cause (even if not fully certain), call submit_root_cause() \
with your best diagnosis, then call final_answer(answer='<one sentence summary>'). \
You MUST call submit_root_cause() before final_answer(). \
Never call final_answer() without a prior submit_root_cause() call. \
Use no more than {max_steps} tool calls. \
Do not repeat the same tool call with identical arguments."""


def build_system_prompt(max_steps: int = 12) -> str:
    """System prompt for agent-full and agent-browser-only."""
    return (_SYSTEM_BASE + _SYSTEM_AGENT_SUFFIX).format(max_steps=max_steps)


def build_baseline_retrieval_system_prompt() -> str:
    """System prompt for baseline-retrieval (no step budget — single LLM call)."""
    return _SYSTEM_BASE


# ── Shared task / user prompt ─────────────────────────────────────────────────
# Injected from alert.json. The scenario_id field must be stripped by the caller
# before passing the alert dict here.

_TASK_PROMPT_TEMPLATE = """\
[{severity}] {title}
{description}
Reported at: {triggered_at}

Diagnose the root cause of this failure.\
"""

_TASK_PROMPT_FALLBACK = "A failure has been observed. Diagnose the root cause."


def build_task_prompt(alert: dict | None) -> str:
    """
    Build the task/user prompt from the scenario alert.

    Args:
        alert: dict loaded from alert.json with scenario_id already stripped,
               or None to use the generic fallback.
    """
    if not alert:
        return _TASK_PROMPT_FALLBACK
    return _TASK_PROMPT_TEMPLATE.format(
        severity=alert.get("severity", "high").upper(),
        title=alert.get("title", "CUJ failure detected"),
        description=alert.get("description", "A failure has been observed."),
        triggered_at=alert.get("triggered_at", "unknown"),
    )


# ── baseline-retrieval prompt ─────────────────────────────────────────────────
# The alert text is used both as the BM25 query and as the task framing in the
# user message. The persona lives in the system prompt (build_baseline_retrieval_system_prompt).


def build_baseline_retrieval_prompt(
    alert: dict | None,
    evidence_chunks: list[str],
    component_values: list[str] | tuple[str, ...] | None = None,
    type_values: list[str] | tuple[str, ...] | None = None,
    top_k: int = 20,
) -> str:
    """
    Build the user-turn prompt for baseline-retrieval.

    Args:
        alert: dict from alert.json (scenario_id stripped), used as task framing.
        evidence_chunks: top-k BM25-retrieved text chunks from the tool cache.
        component_values: app-scoped allowed component enum values.
        type_values: globally allowed root-cause type enum values.
        top_k: number of chunks (shown in prompt header for transparency).
    """
    task_header = build_task_prompt(alert)
    evidence_text = "\n".join(f"  - {c}" for c in evidence_chunks)
    component_hint = ", ".join(component_values or [])
    type_hint = ", ".join(type_values or [])
    enum_hint = ""
    if component_hint or type_hint:
        enum_hint = (
            "\n\nUse these exact canonical enums in your JSON response:\n"
            f"- component: {component_hint or 'unknown'}\n"
            f"- type: {type_hint or 'unknown'}\n"
            "- layer: backend, infrastructure, frontend"
        )
    return (
        f"{task_header}\n\n"
        f"Retrieved evidence (top {top_k} chunks by BM25 relevance):\n{evidence_text}\n\n"
        f"{enum_hint}\n\n"
        f"Based on this evidence, identify the root cause. "
        f"Respond with a JSON object exactly matching:\n"
        f'{{"component": "...", "layer": "backend|infrastructure|frontend", '
        f'"type": "...", "explanation": "...", "evidence_ids": ["..."]}}'
    )
