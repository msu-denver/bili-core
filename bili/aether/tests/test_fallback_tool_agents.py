"""Tests for agents that have both tools and a fallback model.

The models are stubbed at ``load_model``; everything above it is real: the
chain built by ``create_llm``, LangChain's ``create_agent``, and the node that
``generate_agent_node`` returns.
"""

import asyncio
from unittest.mock import patch

import pytest
from langchain_aws import ChatBedrockConverse
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableBinding
from langchain_core.tools import tool

from bili.aether.compiler.agent_generator import generate_agent_node
from bili.aether.schema import AgentSpec
from bili.iris.nodes.react_agent_node import build_react_agent_node
from bili.iris.providers.fallback import FallbackLLM

_CACHE_POINT = {"cachePoint": {"type": "default"}}


class RateLimitError(Exception):
    """Named like the SDK error, so the default policy falls back on it."""


@tool
def lookup(city: str) -> str:
    """Return the weather in a city."""
    return f"sunny in {city}"


def _answer(messages, bound):
    """Call the tool first, then repeat what it returned."""
    if not bound:
        return AIMessage(content="no tools bound")
    if messages[-1].type == "tool":
        return AIMessage(content=messages[-1].content)
    call = {"name": "lookup", "args": {"city": "Denver"}, "id": "call-1"}
    return AIMessage(content="", tool_calls=[call])


class _ToolModel(BaseChatModel):
    """A chat model that uses its tools, or fails while it is down."""

    down: bool = False
    seen: list = []

    @property
    def _llm_type(self):
        return "stub"

    def bind_tools(self, tools, **kwargs):
        return RunnableBinding(
            bound=self, kwargs={"tools": [item.name for item in tools]}
        )

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append((messages, kwargs.get("tools")))
        if self.down:
            raise RateLimitError("rate limited")
        message = _answer(messages, kwargs.get("tools"))
        return ChatResult(generations=[ChatGeneration(message=message)])


class _BedrockModel(ChatBedrockConverse):
    """A cacheable Bedrock model that is always throttled."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        assert _CACHE_POINT in messages[0].content
        raise RateLimitError("throttled")


def _spec(**kwargs):
    fields = {
        "agent_id": "weather",
        "role": "assistant",
        "objective": "Answer questions about the weather.",
        "model_name": "gpt-4o",
        "fallback_models": ["claude-opus-4-8"],
        "tools": ["lookup"],
    }
    return AgentSpec(**{**fields, **kwargs})


def _run(models, **spec):
    """Compile and run the agent, with *models* in the order they load."""
    with (
        patch(
            "bili.iris.loaders.llm_loader.load_model", side_effect=list(models)
        ) as load,
        patch("bili.aether.compiler.llm_resolver.resolve_tools", return_value=[lookup]),
    ):
        node = generate_agent_node(_spec(**spec))
        question = HumanMessage(content="What is the weather in Denver?")
        result = node({"messages": [question], "agent_outputs": {}})
    return result["messages"][-1].content, load.call_count


def test_healthy_first_model_answers_with_its_tools():
    """The fallback is neither called nor loaded."""
    content, loads = _run([_ToolModel(seen=[])])

    assert content == "sunny in Denver"
    assert loads == 1


def test_fallback_answers_with_the_tools_still_bound():
    """The tool is called by the fallback, which is loaded only once."""
    first, second = _ToolModel(down=True, seen=[]), _ToolModel(seen=[])

    content, loads = _run([first, second])

    assert content == "sunny in Denver"
    assert loads == 2
    assert [bound for _, bound in first.seen] == [["lookup"]] * 2
    assert [bound for _, bound in second.seen] == [["lookup"]] * 2


def test_fallback_does_not_receive_the_cache_point_of_a_bedrock_model():
    """Another provider rejects the block that Bedrock caching adds."""
    first = _BedrockModel(
        model_id="us.anthropic.claude-sonnet-4-6", region_name="us-east-1"
    )
    second = _ToolModel(seen=[])

    content, _ = _run([first, second])

    assert content == "sunny in Denver"
    for messages, _ in second.seen:
        assert isinstance(messages[0], SystemMessage)
        assert _CACHE_POINT not in messages[0].content
        assert "weather" in str(messages[0].content)


def test_fallback_without_native_tools_is_reported_when_compiling():
    """The error names the agent, the model and its strategy."""
    llama = "remote_aws_bedrock:meta.llama3-8b-instruct-v1:0"

    with pytest.raises(ValueError, match="'weather' has tools.*llama3-8b.*facilitated"):
        _run([_ToolModel(seen=[])], fallback_models=[llama])


def test_fallback_without_native_tools_is_fine_without_tools():
    """An agent without tools may fall back to any model."""
    with patch(
        "bili.iris.loaders.llm_loader.load_model", return_value=_ToolModel(seen=[])
    ):
        generate_agent_node(
            _spec(
                tools=[],
                fallback_models=["remote_aws_bedrock:meta.llama3-8b-instruct-v1:0"],
            )
        )


def test_react_agent_node_falls_back_when_run_async():
    """A graph run with ``ainvoke`` takes the same path."""
    llm = FallbackLLM(_ToolModel(down=True, seen=[]), fallbacks=[_ToolModel(seen=[])])
    agent = build_react_agent_node(tools=[lookup], llm_model=llm)
    question = HumanMessage(content="What is the weather in Denver?")

    result = asyncio.run(agent.ainvoke({"messages": [question]}))

    assert result["messages"][-1].content == "sunny in Denver"
