"""Naming a provider an application registered itself.

Such a provider has no ``LLM_MODELS`` entry, so ``<provider_type>:<model>`` is
the only way an ``AgentSpec`` can reach it.
"""

import sys

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.tools import tool

from bili.aether.compiler import llm_resolver
from bili.aether.compiler.agent_generator import generate_agent_node
from bili.aether.compiler.llm_resolver import (
    create_llm,
    describe_model_resolution,
    resolve_model,
    resolve_prompt_length_limit,
    resolve_supports_tools,
    resolve_tool_strategy,
)
from bili.aether.runtime.executor import execute_mas
from bili.aether.schema import AgentSpec, MASConfig, OutputFormat, WorkflowType
from bili.iris.config.llm_config import LLM_MODELS
from bili.iris.providers.base import LLMProvider
from bili.iris.providers.cli_presets import CliPreset, register_cli_preset
from bili.iris.providers.registry import PROVIDER_REGISTRY

TOY = "toy_echo"


class ToyProvider(LLMProvider):
    """A provider with no catalog of models."""

    responses = ["hello from the toy provider"]
    loaded_with: dict = {}

    def load(self, **kwargs):
        type(self).loaded_with = kwargs
        return FakeListChatModel(responses=self.responses)


@pytest.fixture(name="register")
def _register():
    """Register a provider for one test, then put the registry back."""
    before = {}

    def register(provider_type, provider_class):
        before[provider_type] = PROVIDER_REGISTRY.get(provider_type)
        if before[provider_type] is not None:
            PROVIDER_REGISTRY.unregister(provider_type)
        PROVIDER_REGISTRY.register(provider_type, provider_class)

    yield register
    for provider_type, provider_class in before.items():
        PROVIDER_REGISTRY.unregister(provider_type)
        if provider_class is not None:
            PROVIDER_REGISTRY.register(provider_type, provider_class)


def _agent(**overrides) -> AgentSpec:
    fields = {
        "agent_id": "greeter",
        "role": "greeter",
        "objective": "Say hello to the reader.",
        "model_name": f"{TOY}:anything",
    }
    return AgentSpec(**{**fields, **overrides})


def test_registered_provider_is_nameable(register):
    """The name reaches the provider, with only the model id passed on."""
    register(TOY, ToyProvider)

    resolution = describe_model_resolution(f"{TOY}:some:tag")
    assert (resolution.provider_type, resolution.model_id) == (TOY, "some:tag")
    assert resolution.source == "qualified"
    assert resolution.extra_kwargs == {}

    llm = create_llm(_agent())
    assert llm.invoke("hi").content == "hello from the toy provider"
    assert ToyProvider.loaded_with["model_name"] == "anything"


def test_registered_provider_works_as_a_fallback(register):
    """A fallback name is resolved the same way as the primary."""

    class Failing(ToyProvider):
        """A provider whose model is always down."""

        def load(self, **kwargs):
            class Down(FakeListChatModel):
                """Raises a retryable error."""

                def _call(self, *args, **kwargs):
                    raise ConnectionError("down")

            return Down(responses=["never"])

    register("toy_down", Failing)
    register(TOY, ToyProvider)
    llm = create_llm(
        _agent(model_name="toy_down:x", fallback_models=[f"{TOY}:anything"])
    )
    assert llm.invoke("hi").content == "hello from the toy provider"


def test_catalog_questions_are_answered_as_not_stated(register):
    """No limit and no decode-time schema, and neither raises."""
    register(TOY, ToyProvider)
    assert resolve_tool_strategy(f"{TOY}:anything") == "native"
    assert resolve_supports_tools(f"{TOY}:anything") is True
    assert resolve_prompt_length_limit(f"{TOY}:anything") is None

    create_llm(
        _agent(
            output_format=OutputFormat.STRUCTURED,
            output_schema={"type": "object", "properties": {}},
        )
    )
    assert "structured_output_schema" not in ToyProvider.loaded_with


def test_declared_strategy_runs_the_prompted_tool_loop(register, monkeypatch):
    """A provider that cannot bind tools still gets its agent's tools run."""

    class Facilitated(ToyProvider):
        """Asks for a tool in text, then answers."""

        tool_strategy = "facilitated"
        responses = [
            'Thought: look it up\nAction: lookup\nAction Input: {"word": "tide"}',
            "Final Answer: done",
        ]

    calls = []

    @tool
    def lookup(word: str) -> str:
        """Look a word up."""
        calls.append(word)
        return "found"

    register(TOY, Facilitated)
    assert resolve_tool_strategy(f"{TOY}:anything") == "facilitated"
    assert resolve_supports_tools(f"{TOY}:anything") is False

    monkeypatch.setattr(llm_resolver, "resolve_tools", lambda agent: [lookup])
    node = generate_agent_node(_agent(tools=["lookup"]))
    result = node({"messages": []})
    assert calls == ["tide"]
    assert "done" in result["messages"][-1].content


def test_agent_with_a_tool_runs_on_a_registered_cli_preset(register, monkeypatch):
    """A CLI cannot bind tools, so the agent must not take the native path."""

    @tool
    def lookup(word: str) -> str:
        """Look a word up."""
        return word

    preset = CliPreset(
        command=[sys.executable, "-c", "print('hello from the CLI')"], prompt_via="arg"
    )
    # register() puts the registry back; register_cli_preset() binds the preset.
    register(TOY, ToyProvider)
    PROVIDER_REGISTRY.unregister(TOY)
    register_cli_preset(TOY, preset)
    assert resolve_tool_strategy(f"{TOY}:x") == "mcp"
    assert resolve_supports_tools(f"{TOY}:x") is False

    monkeypatch.setattr(llm_resolver, "resolve_tools", lambda agent: [lookup])
    node = generate_agent_node(_agent(tools=["lookup"]))
    result = node({"messages": []})
    assert "hello from the CLI" in result["messages"][-1].content


def test_catalog_key_wins_over_a_registered_provider(register):
    """Registering over a catalog key does not change what the name means."""

    class Override(ToyProvider):
        """Declares a strategy the catalog does not."""

        tool_strategy = "none"

    entry = LLM_MODELS["remote_openai"]["models"][0]
    names = [f"remote_openai:{entry['model_id']}", "remote_openai:not-cataloged"]
    before = [(resolve_model(n), resolve_tool_strategy(n)) for n in names]
    register("remote_openai", Override)
    assert [(resolve_model(n), resolve_tool_strategy(n)) for n in names] == before


def test_other_names_with_a_colon_do_not_move(register):
    """Sentinel prefixes, local tags and unknown prefixes resolve as before."""
    names = ["ollama:qwen3:14b", "cli:claude"]
    before = [resolve_model(name) for name in names]
    register(TOY, ToyProvider)
    register("ollama", ToyProvider)
    assert [resolve_model(name) for name in names] == before

    for name in ("qwen3:8b", "toy_missing:anything", f"{TOY}:", TOY):
        with pytest.raises(ValueError, match="Cannot resolve model"):
            describe_model_resolution(name)


def test_multi_agent_workflow_runs_on_a_registered_provider(register, tmp_path):
    """Two agents compile and run end to end with no catalog entry."""
    register(TOY, ToyProvider)
    config = MASConfig(
        mas_id="toy_mas",
        name="Toy",
        workflow_type=WorkflowType.SEQUENTIAL,
        checkpoint_enabled=False,
        agents=[_agent(agent_id="first"), _agent(agent_id="second")],
    )
    result = execute_mas(
        config,
        {"messages": [{"role": "user", "content": "hi"}]},
        log_dir=str(tmp_path),
    )
    assert result.success, result.error
    assert [r.agent_id for r in result.agent_results] == ["first", "second"]
    assert "hello from the toy provider" in str(result.final_state["messages"][-1])
