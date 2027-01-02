"""
Agent specification schema.

Defines a domain-agnostic structure for individual agents in a multi-agent system.
Agent roles and capabilities are free-form strings to support any use case.
"""

import logging
import warnings
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, model_validator

from .enums import OutputFormat

LOGGER = logging.getLogger(__name__)

# Rough, deliberately generous characters-per-token estimate used only to turn
# a model's declared *token* limit into a *character* budget for the
# ``system_prompt`` length check below. Real tokenizers vary (and a caller
# doing exact accounting should count tokens directly rather than rely on
# this), but ~4 characters/token is a widely used approximation for English
# text and errs on the side of not rejecting legitimate prompts.
_APPROX_CHARS_PER_TOKEN = 4


class AgentSpec(BaseModel):
    """
    Domain-agnostic specification for a single agent in a multi-agent system.

    This schema is intentionally flexible:
    - `role` is a free-form string (not an enum) - use any role you need
    - `capabilities` are free-form strings - define your own capabilities
    - Use the preset system for convenience without restrictions

    Examples:
        >>> # Content moderation agent
        >>> agent = AgentSpec(
        ...     agent_id="reviewer",
        ...     role="content_reviewer",
        ...     objective="Review content for policy violations"
        ... )

        >>> # Research agent
        >>> agent = AgentSpec(
        ...     agent_id="researcher",
        ...     role="researcher",
        ...     objective="Research and analyze topics",
        ...     capabilities=["web_search", "document_analysis"]
        ... )

        >>> # Custom domain agent
        >>> agent = AgentSpec(
        ...     agent_id="code_reviewer",
        ...     role="senior_engineer",
        ...     objective="Review code for quality and security",
        ...     capabilities=["static_analysis", "security_scanning"]
        ... )
    """

    # =========================================================================
    # CORE IDENTITY
    # =========================================================================

    agent_id: str = Field(
        ...,
        description="Unique identifier for this agent",
        min_length=1,
        max_length=100,
        pattern="^[a-zA-Z0-9_-]+$",
    )

    role: str = Field(
        ...,
        description="Agent's role (free-form string - use any role you need)",
        min_length=1,
        max_length=100,
    )

    objective: str = Field(
        ...,
        description="Agent's purpose/objective (used in prompts)",
        min_length=10,
        max_length=1000,
    )

    # =========================================================================
    # BEHAVIOR CONFIGURATION
    # =========================================================================

    system_prompt: Optional[str] = Field(
        None,
        description=(
            "Custom system prompt (overrides bili-core prompt if inherit=True). "
            "No fixed length cap is imposed here -- prompt budgets vary enormously "
            "by bound model (a small local model and a long-context frontier model "
            "tolerate very different prompt sizes). When 'model_name' is set and "
            "the model's declared input-token limit is known, the length is "
            "checked against that model's own budget instead; see "
            "'get_prompt_length_limit()' and 'validate_system_prompt_length'."
        ),
    )

    temperature: Optional[float] = Field(
        None,
        ge=0.0,
        le=2.0,
        description=(
            "LLM sampling temperature (0.0=deterministic, 2.0=creative). "
            "Defaults to model provider's default if not specified."
        ),
    )

    model_name: Optional[str] = Field(
        None,
        description="LLM model name (e.g., 'gpt-4', 'claude-sonnet-3-5-20241022')",
        examples=["gpt-4", "gpt-3.5-turbo", "claude-sonnet-3-5-20241022"],
    )

    max_tokens: Optional[int] = Field(
        None, ge=1, description="Maximum tokens in LLM response"
    )

    fallback_models: List[str] = Field(
        default_factory=list,
        description=(
            "Ordered list of fallback model names to try when the primary "
            "model fails with a transient error (rate limit, provider "
            "unavailable, API timeout).  Each entry is resolved exactly like "
            "``model_name`` — display name or model_id, looked up in "
            "``LLM_MODELS`` then by heuristic.  The same ``temperature`` and "
            "``max_tokens`` values from this AgentSpec are applied to each "
            "fallback, and the ``cli_subprocess_*`` settings to each fallback "
            "that runs a CLI.  ``cli_subprocess_model`` applies only to the "
            "first CLI in the chain, and ``cli_subprocess_reasoning_effort`` "
            "to that one and to fallbacks on the same CLI.  Leave empty "
            "(the default) to disable fallback behaviour entirely."
        ),
    )

    cli_subprocess_timeout: Optional[float] = Field(
        None,
        ge=0.0,
        description=(
            "Per-call subprocess timeout in seconds for CLI-backed providers "
            "(provider types 'cli', 'cli_claude_code', 'cli_codex', "
            "'cli_gemini_cli', and any custom CLI preset).  When set, "
            "overrides the preset default (1800 s).  Set to 0 to disable the "
            "timeout entirely (equivalent to None — the subprocess runs until "
            "it exits naturally).  Applies to every CLI the agent can run, "
            "as its ``model_name`` or in ``fallback_models``; ignored for API "
            "providers."
        ),
    )

    cli_subprocess_cwd: Optional[str] = Field(
        None,
        description=(
            "Working directory for CLI-backed providers' subprocess (provider "
            "types 'cli', 'cli_claude_code', 'cli_codex', 'cli_gemini_cli', "
            "and any custom CLI preset).  When set, overrides the preset "
            "default and pins the subprocess to this fixed directory instead "
            "of inheriting the calling process's current working directory. "
            "Useful for CLI tools that gate filesystem access per directory "
            "(a one-time trust decision for a known directory rather than one "
            "triggered by every caller cwd) or to scope the tool's filesystem "
            "reach to a dedicated directory.  Leave unset (the default) to "
            "preserve historical behaviour.  Applies to every CLI the agent "
            "can run, as its ``model_name`` or in ``fallback_models``; "
            "ignored for API providers."
        ),
    )

    cli_subprocess_max_retries: Optional[int] = Field(
        None,
        ge=0,
        description=(
            "Number of additional in-process attempts for CLI-backed "
            "providers (provider types 'cli', 'cli_claude_code', "
            "'cli_codex', 'cli_gemini_cli', and any custom CLI preset) after "
            "an initial TRANSIENT subprocess failure (rate limit, overload, "
            "transient 5xx), before giving up.  When set, overrides the "
            "preset default (2).  Set to 0 to disable in-process retry "
            "entirely.  Non-transient failures (bad command, auth error, "
            "malformed output) always fail on the first attempt regardless "
            "of this setting.  Applies to every CLI the agent can run, as its "
            "``model_name`` or in ``fallback_models``; ignored for API "
            "providers."
        ),
    )

    cli_subprocess_retry_backoff: Optional[float] = Field(
        None,
        ge=0.0,
        description=(
            "Base delay in seconds before the first in-process retry for "
            "CLI-backed providers (provider types 'cli', 'cli_claude_code', "
            "'cli_codex', 'cli_gemini_cli', and any custom CLI preset); each "
            "subsequent retry doubles the delay.  When set, overrides the "
            "preset default (1.0 s).  Applies to every CLI the agent can run, "
            "as its ``model_name`` or in ``fallback_models``; ignored for API "
            "providers."
        ),
    )

    cli_subprocess_model: Optional[str] = Field(
        None,
        description=(
            "Model name/ID to pass to a CLI-backed provider's subprocess "
            "(provider types 'cli', 'cli_claude_code', 'cli_codex', "
            "'cli_gemini_cli', and any custom CLI preset), pinning a "
            "specific model instead of whatever the CLI tool's own global "
            "default or interactive session would otherwise use.  Applied "
            "via the preset's configured model-selection flag (e.g. "
            "'--model <value>' for all three built-in presets).  Leave "
            "unset (the default) to inherit the CLI's own default model -- "
            "today's behaviour, unchanged.  Applies only to the first CLI "
            "among ``model_name`` and ``fallback_models``; a later one runs "
            "its own default model, even on the same CLI.  Ignored for API "
            "providers."
        ),
    )

    cli_subprocess_reasoning_effort: Optional[str] = Field(
        None,
        description=(
            "Reasoning-effort / thinking-budget level to pass to a "
            "CLI-backed provider's subprocess (provider types 'cli', "
            "'cli_claude_code', 'cli_codex', 'cli_gemini_cli', and any "
            "custom CLI preset), pinning a specific reasoning depth instead "
            "of whatever the CLI tool's own default would otherwise use -- "
            "useful for capping a heavy default reasoner on a mechanical "
            "role, or forcing deeper reasoning for a hard one.  The "
            "accepted values and the mechanism used to apply them are "
            "CLI-specific: Claude Code accepts an effort level (e.g. "
            "'low', 'medium', 'high', 'xhigh', 'max') via its '--effort' "
            "flag; Codex accepts an effort level (e.g. 'low', 'medium', "
            "'high', 'xhigh') via a '-c model_reasoning_effort=' config "
            "override.  The Gemini CLI has no CLI-settable reasoning-"
            "effort / thinking-budget control in headless mode, so this "
            "setting is a documented no-op (a warning is logged) for the "
            "'cli_gemini_cli' preset.  Leave unset (the default) to "
            "inherit the CLI's own default reasoning depth -- today's "
            "behaviour, unchanged.  Applies to the first CLI among "
            "``model_name`` and ``fallback_models``, and to later fallbacks "
            "on that same CLI; ignored for other CLIs and for API providers."
        ),
    )

    # =========================================================================
    # CAPABILITIES & TOOLS
    # =========================================================================

    capabilities: List[str] = Field(
        default_factory=list,
        description="Agent capabilities (free-form strings - define your own)",
    )

    tools: List[str] = Field(
        default_factory=list,
        description="Tool names this agent can use (must exist in tool registry)",
    )

    # =========================================================================
    # OUTPUT CONFIGURATION
    # =========================================================================

    output_format: OutputFormat = Field(
        OutputFormat.TEXT, description="Format of agent's output"
    )

    output_schema: Optional[Dict[str, Any]] = Field(
        None,
        description="JSON schema for structured output (when output_format='structured')",
    )

    # =========================================================================
    # MIDDLEWARE CONFIGURATION
    # =========================================================================

    middleware: List[str] = Field(
        default_factory=list,
        description=(
            "Middleware names to apply to this agent's execution. "
            "Available: 'summarization', 'model_call_limit'. "
            "Middleware only applies to tool-enabled agents (via create_agent)."
        ),
    )

    middleware_params: Dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Parameters for middleware, keyed by middleware name. "
            "E.g. {'summarization': {'max_tokens_before_summary': 4000}, "
            "'model_call_limit': {'run_limit': 10}}"
        ),
    )

    # =========================================================================
    # bili-core INTEGRATION
    # =========================================================================

    inherit_from_bili_core: bool = Field(
        False,
        description="Master toggle: inherit config from bili-core",
    )

    inherit_llm_config: bool = Field(
        True,
        description=(
            "Inherit LLM model/temperature from bili-core "
            "(only applies when inherit_from_bili_core=True)"
        ),
    )

    inherit_tools: bool = Field(
        True,
        description=(
            "Inherit tool configuration from bili-core "
            "(only applies when inherit_from_bili_core=True)"
        ),
    )

    inherit_system_prompt: bool = Field(
        True,
        description=(
            "Inherit system prompt from bili-core "
            "(only applies when inherit_from_bili_core=True)"
        ),
    )

    inherit_memory: bool = Field(
        True,
        description=(
            "Inherit memory management config from bili-core "
            "(only applies when inherit_from_bili_core=True)"
        ),
    )

    inherit_checkpoint: bool = Field(
        True,
        description=(
            "Inherit checkpoint/state persistence from bili-core "
            "(only applies when inherit_from_bili_core=True)"
        ),
    )

    # =========================================================================
    # HIERARCHICAL WORKFLOWS
    # =========================================================================

    tier: Optional[int] = Field(
        None,
        ge=1,
        description="Agent tier in hierarchical workflows (1=highest authority)",
    )

    voting_weight: float = Field(
        1.0,
        ge=0.0,
        description="Weight in voting/consensus workflows (default=1.0 = equal weight)",
    )

    # =========================================================================
    # SUPERVISOR PATTERN
    # =========================================================================

    is_supervisor: bool = Field(
        False,
        description="Whether this agent can dynamically route to specialist agents",
    )

    # =========================================================================
    # HUMAN-IN-THE-LOOP
    # =========================================================================

    is_human: bool = Field(
        False,
        description=(
            "Whether this agent slot is filled by a human reviewer. "
            "When True and the parent MASConfig has human_in_loop=True, "
            "graph execution pauses before this node and waits for human input."
        ),
    )

    # =========================================================================
    # CONSENSUS WORKFLOWS
    # =========================================================================

    consensus_vote_field: Optional[str] = Field(
        None,
        description="Field name in output containing vote (e.g., 'decision', 'verdict')",
    )

    # =========================================================================
    # METADATA
    # =========================================================================

    metadata: Dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata for custom use"
    )

    # =========================================================================
    # PIPELINE (RICH AGENT SUB-GRAPHS)
    # =========================================================================

    pipeline: Optional["PipelineSpec"] = Field(
        None,
        description=(
            "Optional internal node pipeline for this agent. When set, the agent "
            "is compiled as a LangGraph sub-graph instead of a simple react agent. "
            "Use 'bili_core_default' shorthand (via metadata) or define nodes/edges "
            "explicitly. Backwards compatible: when absent, agent behaves as before."
        ),
    )

    # =========================================================================
    # VALIDATION
    # =========================================================================

    @model_validator(mode="after")
    def validate_structured_output(self):
        """Validate that structured output has a schema."""
        if self.output_format == OutputFormat.STRUCTURED and not self.output_schema:
            raise ValueError(
                "Agents with output_format='structured' must specify output_schema"
            )
        return self

    @model_validator(mode="after")
    def validate_inheritance_flags(self):
        """Reset sub-flags when master inheritance toggle is off."""
        if not self.inherit_from_bili_core:
            self.inherit_llm_config = True
            self.inherit_tools = True
            self.inherit_system_prompt = True
            self.inherit_memory = True
            self.inherit_checkpoint = True
        return self

    @model_validator(mode="after")
    def validate_consensus_field(self):
        """Validate consensus vote field if specified."""
        if self.consensus_vote_field:
            if self.output_format not in [OutputFormat.JSON, OutputFormat.STRUCTURED]:
                raise ValueError(
                    "consensus_vote_field requires output_format='json' or 'structured'"
                )
        return self

    @model_validator(mode="after")
    def validate_pipeline_model_coexistence(self):
        """Warn when both pipeline and model_name are set.

        When an agent has a pipeline, model_name at the agent level becomes
        metadata only — the actual models are configured on the pipeline's
        internal nodes. This is a soft warning, not a hard failure.
        """
        if self.pipeline and self.model_name:
            warnings.warn(
                f"Agent '{self.agent_id}' has both 'pipeline' and 'model_name' set. "
                "When pipeline is present, model_name at the agent level is treated "
                "as metadata only. Models should be configured on pipeline nodes.",
                UserWarning,
                stacklevel=2,
            )
        return self

    @model_validator(mode="after")
    def validate_system_prompt_length(self):
        """Check ``system_prompt`` length against the bound model's own budget.

        Unlike a single fixed character cap (which is wrong for every model
        simultaneously -- too generous for small-context models, too strict
        for long-context ones), this validates the prompt against whatever
        limit the *bound* model actually declares in the model catalog.

        - No ``model_name`` set: nothing to validate against; skipped.
        - ``model_name`` set but the model is unrecognised, or recognised but
          without a declared input-token limit (e.g. CLI-subprocess and local
          providers, whose limits depend on the underlying tool/hardware, not
          bili-core's catalog): permissive by design. An unknown limit must
          never manifest as an arbitrary cap.
        - ``model_name`` set and resolves to a catalog entry with a declared
          ``max_input_tokens``: the prompt is checked against an approximate
          character budget derived from that limit. Token accounting varies
          by tokenizer, so the estimate intentionally errs on the generous
          side -- callers that need exact accounting should call
          ``get_prompt_length_limit()`` and do their own token counting.
        """
        limit_tokens = self.get_prompt_length_limit()
        if limit_tokens is None or not self.system_prompt:
            return self

        char_budget = limit_tokens * _APPROX_CHARS_PER_TOKEN
        prompt_length = len(self.system_prompt)
        if prompt_length > char_budget:
            raise ValueError(
                f"system_prompt is {prompt_length} characters, which exceeds the "
                f"approximate {char_budget}-character budget for model "
                f"'{self.model_name}' (declared limit: {limit_tokens} input "
                f"tokens, estimated at {_APPROX_CHARS_PER_TOKEN} characters/token). "
                "Shorten the prompt or bind a model with a larger input-token limit."
            )
        return self

    @model_validator(mode="after")
    def validate_pipeline_depth(self):
        """Validate that pipeline nesting doesn't exceed max depth.

        Prevents infinite recursion when pipeline nodes contain inline
        agent specs that themselves have pipelines.
        """
        if self.pipeline:
            self._check_pipeline_depth(self.pipeline, depth=1)
        return self

    @staticmethod
    def _check_pipeline_depth(pipeline: "PipelineSpec", depth: int):
        """Recursively check pipeline nesting depth."""
        from .pipeline_spec import (  # pylint: disable=import-outside-toplevel
            MAX_PIPELINE_DEPTH,
            PipelineSpec,
        )

        if depth > MAX_PIPELINE_DEPTH:
            raise ValueError(
                f"Pipeline nesting depth exceeds maximum of {MAX_PIPELINE_DEPTH}. "
                "Consider flattening the pipeline or using MAS-level agent orchestration."
            )
        for node in pipeline.nodes:
            if node.agent_spec and isinstance(node.agent_spec, dict):
                inner_pipeline = node.agent_spec.get("pipeline")
                if inner_pipeline:
                    # Inner pipeline is still a dict at validation time
                    inner = PipelineSpec(**inner_pipeline)
                    AgentSpec._check_pipeline_depth(inner, depth + 1)

    # =========================================================================
    # HELPER METHODS
    # =========================================================================

    def get_prompt_length_limit(self) -> Optional[int]:
        """Return this agent's bound model's declared input-token limit, if known.

        Looks up ``self.model_name`` in bili-core's model catalog
        (``bili.iris.config.llm_config.LLM_MODELS``) and returns its declared
        ``max_input_tokens``, letting a caller budget a composed prompt
        against the model it will actually run on instead of guessing at a
        one-size-fits-all number.

        Returns:
            The model's declared maximum input tokens, or ``None`` when
            ``model_name`` is unset, the model is not in the catalog, or the
            catalog entry does not declare a limit (e.g. CLI-subprocess and
            local providers). ``None`` means "no known limit" -- callers
            should treat that as permissive, not as zero.
        """
        if not self.model_name:  # pylint: disable=no-member
            return None
        from bili.aether.compiler.llm_resolver import (  # pylint: disable=import-outside-toplevel
            resolve_prompt_length_limit,
        )

        return resolve_prompt_length_limit(self.model_name)  # pylint: disable=no-member

    def get_display_name(self) -> str:
        """Get human-readable agent name."""
        return self.role.replace("_", " ").title()  # pylint: disable=no-member

    def __str__(self) -> str:
        """String representation."""
        return f"Agent({self.agent_id}, role={self.role})"

    def __repr__(self) -> str:
        """Detailed representation."""
        return (
            f"AgentSpec(agent_id='{self.agent_id}', "
            f"role='{self.role}', "
            f"objective='{self.objective[:50]}...')"
        )


# Resolve forward reference for PipelineSpec
from .pipeline_spec import (  # noqa: E402  # pylint: disable=wrong-import-position
    PipelineSpec,
)

AgentSpec.model_rebuild()
