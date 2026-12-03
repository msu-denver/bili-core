"""Tests for the session-wide AppTest default timeout set in the root conftest.

Streamlit's AppTest fails any script run that exceeds its default budget, and
its shipped default is short enough to fail healthy scripts on a loaded CI
runner. The repository-root ``conftest.py`` raises that default for every
AppTest factory. These tests pin that the raised default is in force, that an
explicit timeout still wins, and that ``from_file`` still resolves a relative
path against the calling test file.
"""

# pylint: disable=protected-access

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

# The default_timeout Streamlit ships on every AppTest factory.
_STREAMLIT_SHIPPED_DEFAULT = 3


def _function_script():
    """Script body for AppTest.from_function."""
    import streamlit as st  # pylint: disable=import-outside-toplevel

    st.markdown("from function")


@pytest.mark.parametrize(
    "build",
    [
        lambda: AppTest.from_string("import streamlit as st\nst.markdown('x')"),
        lambda: AppTest.from_function(_function_script),
        lambda: AppTest.from_file(Path(__file__).name),
    ],
    ids=["from_string", "from_function", "from_file"],
)
def test_factories_default_above_streamlit_default(build):
    """Every factory builds an AppTest whose default exceeds Streamlit's."""
    assert build().default_timeout > _STREAMLIT_SHIPPED_DEFAULT


def test_explicit_default_timeout_still_wins():
    """A default_timeout passed by the test overrides the session default."""
    at = AppTest.from_string("pass", default_timeout=7)
    assert at.default_timeout == 7


def test_from_file_relative_path_resolves_against_calling_file():
    """from_file resolves a relative path against this file, not the conftest.

    A relative name that exists only beside this test file proves the
    session-wide default did not change which file counts as the caller.
    """
    at = AppTest.from_file(Path(__file__).name)
    assert Path(at._script_path) == Path(__file__)


def test_script_slower_than_streamlit_default_completes():
    """A healthy script that outlasts Streamlit's 3 s default still finishes."""
    at = AppTest.from_string(
        f"""
import time
import streamlit as st
time.sleep({_STREAMLIT_SHIPPED_DEFAULT + 0.5})
st.markdown("finished")
"""
    )
    at.run()
    assert not at.exception
    assert [m.value for m in at.markdown] == ["finished"]


def test_run_timeout_argument_still_stops_a_slow_script():
    """run(timeout=...) still governs, so a hung script is still caught."""
    at = AppTest.from_string(
        """
import time
time.sleep(1)
"""
    )
    with pytest.raises(RuntimeError, match="timed out after 0.2"):
        at.run(timeout=0.2)
