"""Tests for how a pipeline's ``react_agent`` step calls its agent's tools.

Only the model and the tool lookup are stubbed: the strategy comes from the
catalog, and the workflow is compiled and run.
"""

import asyncio
from unittest.mock import patch

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.tools import tool

from bili.aether.compiler import compile_mas
from bili.aether.compiler.graph_builder import GraphBuilder
from bili.aether.runtime.context import RuntimeContext
from bili.aether.schema import (
    AgentSpec,
    MASConfig,
    PipelineEdgeSpec,
    PipelineNodeSpec,
    PipelineSpec,
    WorkflowType,
)

pytestmark = pytest.mark.filterwarnings("ignore:Agent 'weather' has both:UserWarning")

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


_TURNS = [
    'Thought: check\nAction: lookup\nAction Input: {"city": "Denver"}',
    "Final Answer: it is sunny",
]


class _PromptedModel(BaseChatModel):
    """Plays ``_TURNS``, as a string or as the blocks Bedrock streams."""

    blocks: bool = False
    turns: list = []

    @property
    def _llm_type(self):
        return "stub"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        text = self.turns.pop(0)
        content = [{"type": "text", "text": text}] if self.blocks else text
        message = AIMessage(content=content)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        for piece in self.turns.pop(0).splitlines(keepends=True):
            content = [{"type": "text", "text": piece, "index": 0}]
            message = AIMessageChunk(content=content if self.blocks else piece)
            chunk = ChatGenerationChunk(message=message)
            if run_manager:
                run_manager.on_llm_new_token(piece, chunk=chunk)
            yield chunk


def _invoke(graph, given):
    return graph.invoke(given)


def _stream(graph, given):
    modes = ["messages", "values"]
    return [
        v for mode, v in graph.stream(given, stream_mode=modes) if mode == "values"
    ][-1]


def _astream(graph, given):
    async def collect():
        modes = ["messages", "values"]
        stream = graph.astream(given, stream_mode=modes)
        return [v async for mode, v in stream if mode == "values"]

    return asyncio.run(collect())[-1]


@pytest.mark.parametrize("blocks", [False, True], ids=["text", "blocks"])
@pytest.mark.parametrize("run", [_invoke, _stream, _astream])
def test_step_on_a_facilitated_model_calls_the_tool(run, blocks):
    """A model that can't bind tools gets the prompted loop, streamed or not."""
    calls = []

    @tool
    def lookup(city: str) -> str:
        """Return the weather in a city."""
        calls.append(city)
        return "sunny"

    model = _PromptedModel(blocks=blocks, turns=list(_TURNS))
    with (
        patch("bili.aether.compiler.llm_resolver.create_llm", return_value=model),
        patch("bili.aether.compiler.llm_resolver.resolve_tools", return_value=[lookup]),
    ):
        graph = compile_mas(_config()).compile_graph(checkpointer=False)
        question = HumanMessage(content="What is the weather in Denver?")
        result = run(graph, {"messages": [question]})

    assert calls == ["Denver"]
    assert result["messages"][-1].content == "it is sunny"


def _step_kwargs(config, tools=("T",), node_type="react_agent", **services):
    agent = config.agents[0]
    step = agent.pipeline.nodes[0].model_copy(update={"node_type": node_type})
    context = RuntimeContext()
    for name, value in services.items():
        context.register(name, value)
    with (
        patch("bili.aether.compiler.llm_resolver.create_llm", return_value="LLM"),
        patch(
            "bili.aether.compiler.llm_resolver.resolve_tools", return_value=list(tools)
        ),
    ):
        builder = GraphBuilder(config, runtime_context=context)
        # pylint: disable-next=protected-access
        return builder._build_registry_node_kwargs(agent, step)


@pytest.mark.parametrize(
    "model_name, strategy", [(_LLAMA, "facilitated"), ("gpt-4o", "native")]
)
def test_step_gets_the_strategy_of_its_model(model_name, strategy):
    """The strategy is the one the agent would use without a pipeline."""
    assert _step_kwargs(_config(model_name))["tool_strategy"] == strategy


def test_a_strategy_already_set_wins():
    """Both the step's config and the runtime context come first."""
    step = _step_kwargs(_config(tool_strategy="none"))
    context = _step_kwargs(_config(), tool_strategy="none")
    assert step["tool_strategy"] == context["tool_strategy"] == "none"


@pytest.mark.parametrize(
    "config, options",
    [
        ({"supports_tools": True}, {}),
        ({}, {"supports_tools": False}),
        ({"llm_model": "OTHER"}, {}),
        ({"tools": ()}, {}),
        ({}, {"tools": ()}),
        ({}, {"node_type": "my_react_agent"}),
    ],
    ids=[
        "supports_tools on the step",
        "supports_tools in the context",
        "own model",
        "no tools",
        "tools that failed to load",
        "custom node",
    ],
)
def test_no_strategy_is_passed_when_it_does_not_apply(config, options):
    """It would override a setting, or a model or node it does not fit."""
    assert "tool_strategy" not in _step_kwargs(_config(**config), **options)
