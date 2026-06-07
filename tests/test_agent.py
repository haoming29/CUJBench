from PIL import Image
from smolagents import Tool, ToolCallingAgent
from smolagents.models import (
    ChatMessage,
    ChatMessageToolCall,
    ChatMessageToolCallFunction,
    Model,
)

from harness.agent import make_agent
from harness.prompts import (
    build_baseline_retrieval_system_prompt,
    build_system_prompt,
    build_task_prompt,
)


def test_make_agent_returns_tool_calling_agent():
    agent = make_agent("openai/gpt-4o-mini", tools=[], max_steps=5)
    assert isinstance(agent, ToolCallingAgent)


def test_make_agent_with_system_prompt():
    prompt = build_system_prompt(max_steps=8)
    agent = make_agent("openai/gpt-4o-mini", tools=[], max_steps=8, system_prompt=prompt)
    assert isinstance(agent, ToolCallingAgent)


class _FakeScreenshotTool(Tool):
    name = "fake_screenshot"
    description = "Returns a test screenshot."
    inputs: dict = {}
    output_type = "image"

    def forward(self):
        return Image.new("RGB", (16, 16), color="red")


class _InspectingImageModel(Model):
    def __init__(self):
        super().__init__(model_id="fake-image-inspector")
        self.seen_image_by_call: list[bool] = []

    def generate(self, messages, **kwargs):
        saw_image = any(
            isinstance(getattr(message, "content", None), list)
            and any(part.get("type") == "image" for part in message.content)
            for message in messages
        )
        self.seen_image_by_call.append(saw_image)

        if len(self.seen_image_by_call) == 1:
            return ChatMessage(
                role="assistant",
                content=None,
                tool_calls=[
                    ChatMessageToolCall(
                        id="call_fake_screenshot",
                        type="function",
                        function=ChatMessageToolCallFunction(
                            name="fake_screenshot",
                            arguments={},
                        ),
                    )
                ],
            )

        return ChatMessage(
            role="assistant",
            content=None,
            tool_calls=[
                ChatMessageToolCall(
                    id="call_final_answer",
                    type="function",
                    function=ChatMessageToolCallFunction(
                        name="final_answer",
                        arguments={"answer": "done"},
                    ),
                )
            ],
        )


def test_tool_image_output_is_sent_to_next_model_call():
    agent = make_agent("openai/gpt-4o-mini", tools=[_FakeScreenshotTool()], max_steps=2)
    model = _InspectingImageModel()
    agent.model = model

    assert agent.run("Read the screenshot.") == "done"

    assert model.seen_image_by_call == [False, True]


def test_build_system_prompt_contains_step_budget():
    prompt = build_system_prompt(max_steps=10)
    assert "10" in prompt
    assert "submit_root_cause" in prompt


def test_build_system_prompt_no_distractor_hints():
    prompt = build_system_prompt(max_steps=10)
    assert "EventStream" not in prompt
    assert "DISTRACTOR" not in prompt


def test_build_system_prompt_no_tool_list():
    # Tool descriptions are injected by smolagents; the system prompt must not duplicate them.
    prompt = build_system_prompt(max_steps=10)
    assert "get_traces" not in prompt
    assert "search_logs" not in prompt
    assert "get_error_rate" not in prompt


def test_agent_full_and_browser_only_share_system_prompt():
    # Both conditions use build_system_prompt — unified framing, controlled variable is tool set.
    full_prompt = build_system_prompt(max_steps=12)
    browser_prompt = build_system_prompt(max_steps=8)
    # Same template, different step budget only
    assert "OpenTelemetry Demo" in full_prompt
    assert "OpenTelemetry Demo" in browser_prompt


def test_build_task_prompt_with_alert():
    alert = {
        "severity": "high",
        "title": "CUJ failure detected: checkout",
        "description": "Playwright checkout test failed",
        "triggered_at": "2026-04-10T06:42:16Z",
    }
    prompt = build_task_prompt(alert)
    assert "HIGH" in prompt
    assert "checkout" in prompt
    assert "Playwright checkout test failed" in prompt
    assert "scenario_id" not in prompt


def test_build_task_prompt_without_alert():
    prompt = build_task_prompt(None)
    assert len(prompt) > 0
    assert "failure" in prompt.lower()


def test_baseline_retrieval_system_prompt_matches_agent_base():
    # baseline-retrieval system prompt is a strict subset of the agent system prompt.
    retrieval_sys = build_baseline_retrieval_system_prompt()
    agent_sys = build_system_prompt(max_steps=12)
    assert "OpenTelemetry Demo" in retrieval_sys
    assert "submit_root_cause" not in retrieval_sys  # no step instructions
    assert "submit_root_cause" in agent_sys
