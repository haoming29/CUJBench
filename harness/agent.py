"""
Model-agnostic agent factory using smolagents + LiteLLM.

Model ID conventions:
  Pass the bare OpenRouter slug and OPENROUTER_API_KEY will be used automatically:
    "openai/gpt-5.4"
    "anthropic/claude-sonnet-4.6"
    "meta-llama/llama-4-scout"

  Pin to a specific OpenRouter backend with a colon suffix:
    "meta-llama/llama-4-scout:groq"      → routes to Groq
    "meta-llama/llama-4-scout:deepinfra" → routes to DeepInfra

  Already-prefixed IDs pass through unchanged:
    "openrouter/openai/gpt-5.4"

  Without OPENROUTER_API_KEY, the model_id is passed to LiteLLM directly
  (direct provider key required):
    "anthropic/claude-3-5-sonnet-20241022"  + ANTHROPIC_API_KEY

Any model supported by LiteLLM works by changing one string.
See: https://docs.litellm.ai/docs/providers
"""

from __future__ import annotations

import ast
import json
import os
import re

import PIL.Image
from smolagents import LiteLLMModel, PromptTemplates, Tool, ToolCallingAgent
from smolagents.agent_types import AgentImage
from smolagents.agents import EMPTY_PROMPT_TEMPLATES, ToolOutput
from smolagents.models import ChatMessage, ChatMessageToolCall, ChatMessageToolCallFunction

# Strips GLM reasoning/thinking tokens emitted by GLM-4v reasoning models.
# These appear in both tool call argument strings (corrupting JSON) and in the
# response content field (accumulating in conversation history and ballooning context).
_GLM_THINK_RE = re.compile(
    r"<\|begin_of_box\|>.*?<\|end_of_box\|>|<think>.*?</think>"
    r"|<\|begin_of_box\|>|<\|end_of_box\|>|</think>|<think>",
    re.DOTALL,
)


class _GLMSafeModel(LiteLLMModel):
    """
    LiteLLMModel subclass that strips GLM-4v reasoning/thinking tokens from
    tool call argument strings to prevent JSON parse errors.

    GLM reasoning models embed <|begin_of_box|>...</|end_of_box|> thinking
    blocks inside tool call argument strings, corrupting the JSON.  Stripping
    them here lets smolagents parse the arguments correctly.
    """

    def generate(self, messages, **kwargs):
        result = super().generate(messages, **kwargs)

        # Strip thinking tokens from tool call arguments to prevent JSON corruption
        if result.tool_calls:
            for tc in result.tool_calls:
                if tc.function and isinstance(tc.function.arguments, str):
                    cleaned = _GLM_THINK_RE.sub("", tc.function.arguments).strip()
                    if cleaned != tc.function.arguments:
                        tc.function.arguments = cleaned

        return result


def _extract_qwen_tool_calls(content: str) -> tuple[list | None, str | None]:
    """
    Detect and parse Qwen's text-embedded tool call block.

    Qwen appends tool calls as Python dict literals in plain text instead of
    using the structured tool-call API:
        <reasoning text>
        Calling tools:
        [{'id': '...', 'type': 'function', 'function': {'name': '...', 'arguments': {...}}}]

    Returns (raw_call_list, text_before_block) if found, else (None, None).
    Uses bracket counting to handle nested dicts across lines.
    """
    marker = "Calling tools:\n"
    idx = content.find(marker)
    if idx == -1:
        return None, None

    start = idx + len(marker)
    if start >= len(content) or content[start] != "[":
        return None, None

    depth = 0
    end = start
    for i, ch in enumerate(content[start:], start):
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    else:
        return None, None

    try:
        raw_calls = ast.literal_eval(content[start:end])
    except Exception:
        return None, None

    text_before = content[:idx].rstrip() or None
    return raw_calls, text_before


_LLAMA_JSON_HINT = (
    "\n\nFallback JSON format: if the structured tool_call API is unavailable, "
    "respond with a single valid JSON object only — no other text:\n"
    '{"name": "<tool_name>", "arguments": {<key>: <value>, ...}}'
)


def _inject_tool_json_hint(messages: list) -> list:
    """
    Append a brief JSON-format reminder to the system message.

    Groq's json_object mode requires the word 'json' somewhere in the prompt.
    This hint satisfies that requirement and guides the model toward emitting a
    parseable JSON tool call when it cannot use the structured tool_calls API.
    Leaves all other messages unchanged.
    """
    patched = []
    injected = False
    for msg in messages:
        if not injected and getattr(msg, "role", None) == "system":
            content = getattr(msg, "content", "") or ""
            if isinstance(content, str):
                msg = ChatMessage(role="system", content=content + _LLAMA_JSON_HINT)
            injected = True
        patched.append(msg)
    return patched


def _extract_llama_tool_calls(content: str) -> list | None:
    """
    Attempt to parse a JSON tool call from LLaMA plain-text content.

    LLaMA models on providers that ignore tool_choice="auto" sometimes return
    the intended tool call as a JSON object in the response body instead of
    via the structured tool_calls API field.  This function extracts it.

    Handles:
      {"name": "tool_name", "arguments": {...}}
      [{"name": "tool_name", "arguments": {...}}]
      ```json\\n{...}\\n```  (markdown code fence)

    Returns a list of ChatMessageToolCall if a valid call is found, else None.
    """
    if not content:
        return None

    text = content.strip()

    # Try markdown code fence first
    fence_match = re.search(r"```(?:json)?\s*\n([\s\S]*?)\n```", text)
    if fence_match:
        text = fence_match.group(1).strip()
    else:
        # Extract outermost JSON object or array by bracket counting
        json_text = None
        for start_char, end_char in [("{", "}"), ("[", "]")]:
            idx = text.find(start_char)
            if idx == -1:
                continue
            depth = 0
            for i, ch in enumerate(text[idx:], idx):
                if ch == start_char:
                    depth += 1
                elif ch == end_char:
                    depth -= 1
                    if depth == 0:
                        json_text = text[idx : i + 1]
                        break
            if json_text:
                break
        if not json_text:
            return None
        text = json_text

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None

    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        return None

    tool_calls = []
    for item in data:
        if not isinstance(item, dict):
            continue
        name = item.get("name") or item.get("tool") or item.get("tool_name")
        arguments = item.get("arguments") or item.get("parameters") or item.get("input") or {}
        if not name:
            continue
        tool_calls.append(
            ChatMessageToolCall(
                id=f"call_{len(tool_calls)}",
                type="function",
                function=ChatMessageToolCallFunction(
                    name=name,
                    arguments=json.dumps(arguments)
                    if not isinstance(arguments, str)
                    else arguments,
                ),
            )
        )
    return tool_calls if tool_calls else None


class _LlamaSafeModel(LiteLLMModel):
    """
    LiteLLMModel subclass for LLaMA models routed via OpenRouter.

    All known OpenRouter providers (Groq, Google Vertex) reject
    tool_choice="required" for LLaMA models with HTTP 400 or empty generation.
    This wrapper forces "auto" so requests succeed, injects a JSON-format hint
    into the system message, and promotes any JSON-format tool call found in
    plain-text content to a proper ChatMessageToolCall so smolagents can execute it.

    Failure mode: the model sometimes writes narrative text instead of calling a
    tool.  smolagents stores these as recoverable AgentParsingError steps so the
    run completes (at lower mandatory_coverage).  This is the expected behaviour
    for LLaMA 4 Scout on current providers and is recorded as-is in transcripts.
    """

    def generate(self, messages, **kwargs):
        kwargs["tool_choice"] = "auto"
        messages = _inject_tool_json_hint(messages)

        result = super().generate(messages, **kwargs)
        if result.tool_calls:
            return result  # model used the structured API correctly

        content = result.content or ""
        tool_calls = _extract_llama_tool_calls(content)
        if tool_calls:
            result.tool_calls = tool_calls
            result.content = None
        return result


class _QwenSafeModel(LiteLLMModel):
    """
    LiteLLMModel subclass that rescues Qwen's text-embedded tool calls.

    Qwen3-VL emits tool calls as Python dict literals in the response content
    (single-quoted, OpenAI chat-completion format) rather than via the
    structured tool_calls API field.  This wrapper detects that pattern,
    parses it with ast.literal_eval, and promotes the calls into proper
    ChatMessageToolCall objects so smolagents can execute them.
    """

    def generate(self, messages, **kwargs):
        result = super().generate(messages, **kwargs)
        if result.tool_calls:
            return result  # model used the API correctly — nothing to do

        content = result.content or ""
        raw_calls, text_before = _extract_qwen_tool_calls(content)
        if not raw_calls:
            return result

        tool_calls = []
        for c in raw_calls:
            fn = c.get("function", {})
            name = fn.get("name")
            if not name:
                continue
            arguments = fn.get("arguments", {})
            tool_calls.append(
                ChatMessageToolCall(
                    id=c.get("id", ""),
                    type=c.get("type", "function"),
                    function=ChatMessageToolCallFunction(
                        name=name,
                        arguments=json.dumps(arguments)
                        if not isinstance(arguments, str)
                        else arguments,
                    ),
                )
            )

        if tool_calls:
            result.tool_calls = tool_calls
            result.content = text_before  # strip the raw tool-call block
        return result


class CujToolCallingAgent(ToolCallingAgent):
    """
    ToolCallingAgent variant that forwards image tool outputs to the next model call.

    smolagents stores AgentImage tool outputs in agent state and records only the
    textual placeholder "Stored 'image.png' in memory." as the observation. CUJBench
    screenshot tools need the actual image in ActionStep.observations_images so the
    following model step receives multimodal content.
    """

    def process_tool_calls(self, chat_message, memory_step):
        observed_images: list[PIL.Image.Image] = []
        for output in super().process_tool_calls(chat_message, memory_step):
            if isinstance(output, ToolOutput) and isinstance(output.output, AgentImage):
                observed_images.append(output.output.to_raw())
            yield output

        if observed_images:
            memory_step.observations_images = (
                memory_step.observations_images or []
            ) + observed_images


MAX_TOKENS = (
    8192  # per-call output token cap; balances response quality vs OpenRouter credit reservation
)

# Map lowercase suffix → OpenRouter provider name (case-sensitive in their API)
_PROVIDER_ALIASES: dict[str, str] = {
    "groq": "Groq",
    "deepinfra": "DeepInfra",
    "together": "Together",
    "fireworks": "Fireworks",
    "aws": "AWS Bedrock",
    "azure": "Azure",
    "google": "Google",
}


def _resolve_model_id(model_id: str) -> tuple[str, dict]:
    """
    Parse model_id, return (litellm_model_id, extra_body).

    Supports 'slug:provider' syntax to pin an OpenRouter backend, e.g.
      "meta-llama/llama-4-scout:groq"
    """
    extra_body: dict = {}
    # Strip colon-provider suffix before the openrouter prefix step
    base = model_id
    if ":" in model_id and not model_id.startswith("openrouter/"):
        parts = model_id.rsplit(":", 1)
        suffix = parts[1].lower()
        if suffix in _PROVIDER_ALIASES:
            base = parts[0]
            provider_name = _PROVIDER_ALIASES[suffix]
            extra_body = {"provider": {"order": [provider_name], "allow_fallbacks": False}}

    # Already fully-qualified for a direct provider — pass through unchanged.
    # e.g. "groq/meta-llama/llama-4-scout-17b-16e-instruct" uses GROQ_API_KEY directly.
    if base.startswith("openrouter/") or base.startswith("groq/"):
        return base, extra_body
    if os.environ.get("OPENROUTER_API_KEY"):
        return f"openrouter/{base}", extra_body
    return base, extra_body


def make_agent(
    model_id: str,
    tools: list[Tool],
    max_steps: int = 12,
    system_prompt: str | None = None,
) -> CujToolCallingAgent:
    """
    Return a CUJBench ToolCallingAgent backed by any LiteLLM-compatible model.

    Pass system_prompt to override the default smolagents system prompt.
    The agent does NOT know the scenario_id — tools are already bound to
    a specific scenario by make_tools() or make_browser_tools().
    """
    resolved_id, extra_body = _resolve_model_id(model_id)
    if "glm" in model_id.lower():
        model_cls = _GLMSafeModel
    elif "qwen" in model_id.lower():
        model_cls = _QwenSafeModel
    elif "llama" in model_id.lower():
        model_cls = _LlamaSafeModel
    else:
        model_cls = LiteLLMModel
    model = model_cls(
        model_id=resolved_id,
        max_tokens=MAX_TOKENS,
        **({"extra_body": extra_body} if extra_body else {}),
    )
    kwargs: dict = {}
    if system_prompt:
        # Merge custom system_prompt into the defaults — keeps other templates intact
        templates = dict(EMPTY_PROMPT_TEMPLATES)
        templates["system_prompt"] = system_prompt
        kwargs["prompt_templates"] = PromptTemplates(**templates)
    return CujToolCallingAgent(tools=tools, model=model, max_steps=max_steps, **kwargs)
