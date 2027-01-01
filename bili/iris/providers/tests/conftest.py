"""Shared fixtures for provider tests."""

from unittest.mock import patch

import pytest


@pytest.fixture
def mock_cli_program_resolution():
    """Keep configured argv names in tests that mock process creation."""
    with patch(
        "bili.iris.providers.cli_provider.resolve_cli_program",
        side_effect=lambda program, _env: program,
    ):
        yield
