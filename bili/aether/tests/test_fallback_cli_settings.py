"""A CLI model used as a fallback gets the agent's ``cli_subprocess_*`` settings."""

import logging
from unittest.mock import patch

import pytest

from bili.aether.compiler.llm_resolver import create_llm
from bili.aether.schema.agent_spec import AgentSpec

_LOADER = "bili.iris.loaders.llm_loader.load_model"

_RUN_SETTINGS = {
    "timeout_seconds": None,
    "cwd": "/fixed/workspace",
    "max_retries": 0,
    "retry_backoff_seconds": 3.5,
}
_MODEL_SETTINGS = {"model": "a-model", "reasoning_effort": "high"}
_ALL_KEYS = {**_RUN_SETTINGS, **_MODEL_SETTINGS}.keys()


def _cli_settings_per_model(model_name, fallbacks, **overrides):
    """Run the chain until its last model answers; return what each was loaded with."""
    loaded = []

    def _load(provider_type, **kwargs):
        loaded.append((provider_type, kwargs))

        class _Model:  # pylint: disable=too-few-public-methods
            """Fail as an overloaded model does, except for the last in the chain."""

            def invoke(self, *_args, **_kwargs):
                """Answer, or raise a retryable error."""
                if len(loaded) <= len(fallbacks):
                    raise TimeoutError("overloaded")
                return "answer"

        return _Model()

    settings = {
        "cli_subprocess_timeout": 0,
        "cli_subprocess_cwd": "/fixed/workspace",
        "cli_subprocess_max_retries": 0,
        "cli_subprocess_retry_backoff": 3.5,
        "cli_subprocess_model": "a-model",
        "cli_subprocess_reasoning_effort": "high",
        **overrides,
    }
    agent = AgentSpec(
        agent_id="writer",
        role="writer",
        objective="Write a short answer",
        model_name=model_name,
        fallback_models=fallbacks,
        **settings,
    )
    with patch(_LOADER, side_effect=_load):
        assert create_llm(agent).invoke("question") == "answer"
    return [
        (provider, {key: kwargs[key] for key in _ALL_KEYS if key in kwargs})
        for provider, kwargs in loaded
    ]


def test_cli_fallback_of_an_api_model_gets_every_setting():
    """Only the fallback runs a CLI, so the settings can be for nothing else."""
    assert _cli_settings_per_model("gpt-4o", ["Claude Code CLI"]) == [
        ("remote_openai", {}),
        ("cli_claude_code", {**_RUN_SETTINGS, **_MODEL_SETTINGS}),
    ]


def test_fallback_on_another_cli_keeps_its_own_model(caplog):
    """A model name and an effort level of one CLI mean nothing to another."""
    with caplog.at_level(logging.WARNING):
        loaded = _cli_settings_per_model("Claude Code CLI", ["Codex CLI"])
    assert loaded == [
        ("cli_claude_code", {**_RUN_SETTINGS, **_MODEL_SETTINGS}),
        ("cli_codex", _RUN_SETTINGS),
    ]
    assert (
        "cli_subprocess_model and cli_subprocess_reasoning_effort not applied "
        "to the fallback provider 'cli_codex'" in caplog.text
    )


def test_fallback_on_the_same_cli_does_not_repeat_the_failed_model(caplog):
    """It is there for when the first model fails, so it runs the CLI's default."""
    with caplog.at_level(logging.WARNING):
        loaded = _cli_settings_per_model("cli_codex:a", ["cli_codex:b"])
    assert loaded == [
        ("cli_codex", {**_RUN_SETTINGS, **_MODEL_SETTINGS}),
        ("cli_codex", {**_RUN_SETTINGS, "reasoning_effort": "high"}),
    ]
    assert "cli_subprocess_model not applied" in caplog.text


def test_model_settings_are_for_the_first_cli_of_the_chain():
    """The order of the chain decides, and an API fallback never gets a setting."""
    loaded = _cli_settings_per_model(
        "gpt-4o", ["Codex CLI", "gpt-4o-mini", "Claude Code CLI", "Codex CLI"]
    )
    assert loaded[1:] == [
        ("cli_codex", {**_RUN_SETTINGS, **_MODEL_SETTINGS}),
        ("remote_openai", {}),
        ("cli_claude_code", _RUN_SETTINGS),
        ("cli_codex", {**_RUN_SETTINGS, "reasoning_effort": "high"}),
    ]


@pytest.mark.parametrize("fallback", ["Claude Code CLI", "Codex CLI"])
def test_settings_left_unset_add_nothing(fallback, caplog):
    """Without the settings a CLI fallback is loaded as before, and not warned about."""
    with caplog.at_level(logging.WARNING):
        loaded = _cli_settings_per_model(
            "Claude Code CLI",
            [fallback],
            cli_subprocess_timeout=None,
            cli_subprocess_cwd=None,
            cli_subprocess_max_retries=None,
            cli_subprocess_retry_backoff=None,
            cli_subprocess_model=None,
            cli_subprocess_reasoning_effort=None,
        )
    assert [settings for _, settings in loaded] == [{}, {}]
    assert "cli_subprocess_model" not in caplog.text
