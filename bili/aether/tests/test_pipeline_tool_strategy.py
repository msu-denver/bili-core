"""Tests for how a pipeline's ``react_agent`` step calls its agent's tools.

Only the model and the tool lookup are stubbed: the strategy comes from the
catalog, and the workflow is compiled and run.
"""

from unittest.mock import patch

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from bili.aether.compiler import compile_mas
from bili.aether.compiler.graph_builder import GraphBuilder
from bili.aether.schema import (
    AgentSpec,
    MASConfig,
    PipelineEdgeSpec,
    PipelineNodeSpec,
    PipelineSpec,
    WorkflowType,
)

_LLAMA = "remote_aws_bedrock:meta.llama3-8b-instruct-v1:0"


def _config(model_name=_LLAMA, tools=("lookup",), **step_config):
    step = PipelineNodeSpec(
        node_id="react", node_type="react_agent", config=step_config
    )
    agent = AgentSpec(
        agent_id="weather",
        role="assistant",
        objective="Answer questions about the weather.",
        model_name=model_name,
        tools=list(tools),
        pipeline=PipelineSpec(
            nodes=[step],
            edges=[PipelineEdgeSpec(from_node="react", to_node="END")],
        ),
    )
    return MASConfig(
        mas_id="weather_mas",
        name="Weather",
        workflow_type=WorkflowType.SEQUENTIAL,
        agents=[agent],
    )


def _step_kwargs(config):
    agent = config.agents[0]
    with (
        patch("bili.aether.compiler.llm_resolver.create_llm", return_value="LLM"),
        patch("bili.aether.compiler.llm_resolver.resolve_tools", return_value=["T"]),
    ):
        # pylint: disable-next=protected-access
        return GraphBuilder(config)._build_registry_node_kwargs(
            agent, agent.pipeline.nodes[0]
        )


@pytest.mark.filterwarnings("ignore:Agent 'weather' has both:UserWarning")
def test_step_on_a_facilitated_model_calls_the_tool():
    """A model that can't bind tools gets the prompted loop."""
    calls = []

    @tool
    def lookup(city: str) -> str:
        """Return the weather in a city."""
        calls.append(city)
        return "sunny"

    model = FakeListChatModel(
        responses=[
            'Thought: check\nAction: lookup\nAction Input: {"city": "Denver"}',
            "Final Answer: it is sunny",
        ]
    )
    with (
        patch("bili.aether.compiler.llm_resolver.create_llm", return_value=model),
        patch("bili.aether.compiler.llm_resolver.resolve_tools", return_value=[lookup]),
    ):
        graph = compile_mas(_config()).compile_graph(checkpointer=False)
        question = HumanMessage(content="What is the weather in Denver?")
        result = graph.invoke({"messages": [question]})

    assert calls == ["Denver"]
    assert "it is sunny" in result["messages"][-1].content


@pytest.mark.filterwarnings("ignore:Agent 'weather' has both:UserWarning")
@pytest.mark.parametrize(
    "model_name, strategy", [(_LLAMA, "facilitated"), ("gpt-4o", "native")]
)
def test_step_gets_the_strategy_of_its_model(model_name, strategy):
    """The strategy is the one the agent would use without a pipeline."""
    assert _step_kwargs(_config(model_name))["tool_strategy"] == strategy


@pytest.mark.filterwarnings("ignore:Agent 'weather' has both:UserWarning")
def test_the_step_config_wins():
    """A strategy set on the step is kept."""
    assert _step_kwargs(_config(tool_strategy="none"))["tool_strategy"] == "none"


@pytest.mark.filterwarnings("ignore:Agent 'weather' has both:UserWarning")
@pytest.mark.parametrize(
    "options",
    [
        {"supports_tools": True},
        {"llm_model": "OTHER"},
        {"tools": ()},
    ],
    ids=["supports_tools", "own model", "no tools"],
)
def test_no_strategy_is_passed_when_it_does_not_apply(options):
    """It would override ``supports_tools``, or belong to another model."""
    assert "tool_strategy" not in _step_kwargs(_config(**options))
