"""Executable lookup for CLI provider subprocesses."""

import ntpath
import os
import subprocess
from unittest.mock import patch

import pytest
from langchain_core.messages import HumanMessage

from bili.iris.providers.cli_program import resolve_cli_program
from bili.iris.providers.cli_provider import CliProvider
from bili.iris.providers.fallback import FallbackLLM, FallbackPolicy


def _script(path, output):
    path.write_text(f"#!/bin/sh\nprintf '{output}'\n", encoding="utf-8")
    path.chmod(0o755)


@pytest.mark.skipif(os.name == "nt", reason="POSIX executable fixture")
def test_bare_command_uses_only_absolute_path_entries(tmp_path, monkeypatch):
    """Working directories and relative PATH entries cannot supply a CLI."""
    current = tmp_path / "current"
    current.mkdir()
    child = tmp_path / "child"
    child.mkdir()
    trusted = tmp_path / "trusted"
    trusted.mkdir()
    _script(current / "sample-tool", "current")
    _script(child / "sample-tool", "child")
    _script(trusted / "sample-tool", "trusted")
    monkeypatch.chdir(current)
    monkeypatch.setenv("PATH", f".:{os.pathsep}:~/bin:{trusted}")

    llm = CliProvider().load(command=["sample-tool"], cwd=str(child))
    assert llm._run_subprocess("prompt") == "trusted"
    assert llm.command == ["sample-tool"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX executable fixture")
def test_program_is_resolved_when_called(tmp_path, monkeypatch):
    """A CLI installed after construction is found on the next call."""
    trusted = tmp_path / "trusted"
    trusted.mkdir()
    monkeypatch.setenv("PATH", str(trusted))
    llm = CliProvider().load(command=["sample-tool"])
    messages = [HumanMessage(content="prompt")]
    with pytest.raises(FileNotFoundError):
        llm.invoke(messages)
    _script(trusted / "sample-tool", "installed")
    assert llm.invoke(messages).content == "installed"


@pytest.mark.skipif(os.name == "nt", reason="POSIX executable fixture")
def test_non_executable_and_directory_are_skipped(tmp_path, monkeypatch):
    """Only executable regular files are candidates on POSIX."""
    directory = tmp_path / "directory"
    directory.mkdir()
    (directory / "sample-tool").mkdir()
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    (blocked / "sample-tool").write_text("untrusted", encoding="utf-8")
    trusted = tmp_path / "trusted"
    trusted.mkdir()
    _script(trusted / "sample-tool", "trusted")
    monkeypatch.setenv("PATH", os.pathsep.join(map(str, (directory, blocked, trusted))))
    assert CliProvider().load(command=["sample-tool"])._run_subprocess("x") == "trusted"


@pytest.mark.skipif(os.name == "nt", reason="POSIX executable fixture")
def test_explicit_relative_command_keeps_subprocess_semantics(tmp_path, monkeypatch):
    """A caller-provided folder remains an explicit program choice."""
    _script(tmp_path / "sample-tool", "explicit")
    monkeypatch.setenv("PATH", "")
    llm = CliProvider().load(command=["./sample-tool"], cwd=str(tmp_path))
    assert llm._run_subprocess("prompt") == "explicit"


def test_empty_first_word_keeps_os_error_type():
    """A malformed but nonempty command reaches the operating system."""
    llm = CliProvider().load(command=[""])
    with pytest.raises(OSError) as original:
        subprocess.run([""], stdin=subprocess.DEVNULL, check=False)
    with pytest.raises(type(original.value)):
        llm._run_subprocess("prompt")


@pytest.mark.skipif(os.name == "nt", reason="POSIX executable fixture")
def test_missing_primary_keeps_fallback_classification(tmp_path, monkeypatch):
    """Missing binaries still raise FileNotFoundError at invocation time."""
    trusted = tmp_path / "trusted"
    trusted.mkdir()
    _script(trusted / "second-tool", "second")
    monkeypatch.setenv("PATH", str(trusted))
    first = CliProvider().load(command=["missing-tool"])
    second = CliProvider().load(command=["second-tool"])
    message = [HumanMessage(content="prompt")]

    with pytest.raises(FileNotFoundError):
        FallbackLLM(primary=first, fallbacks=[second]).invoke(message)
    chain = FallbackLLM(
        primary=first,
        fallbacks=[second],
        policy=FallbackPolicy(retryable_exceptions=(FileNotFoundError,)),
    )
    assert chain.invoke(message).content == "second"


@pytest.mark.skipif(os.name == "nt", reason="POSIX executable fixture")
def test_present_primary_does_not_resolve_missing_fallback(tmp_path, monkeypatch):
    """An unused fallback does not require its program to be installed."""
    trusted = tmp_path / "trusted"
    trusted.mkdir()
    _script(trusted / "first-tool", "first")
    monkeypatch.setenv("PATH", str(trusted))
    chain = FallbackLLM(
        primary=CliProvider().load(command=["first-tool"]),
        fallbacks=[CliProvider().load(command=["missing-tool"])],
    )
    assert chain.invoke([HumanMessage(content="prompt")]).content == "first"


@pytest.mark.parametrize("extension", [".EXE", ".BAT", ".CMD", ".COM"])
def test_windows_pathext_stand_in_skips_unsafe_entries(extension):
    """Windows lookup uses absolute folders and the PATHEXT candidates."""
    good = ntpath.join(r"C:\good", "sample-tool" + extension)
    seen = []

    def is_file(candidate):
        seen.append(candidate)
        return candidate == good

    env = {
        "PATH": r'.;;~/bin;"C:\quoted";C:\missing;C:\good;',
        "PATHEXT": ".EXE;.BAT;.CMD;.COM",
    }
    with patch("bili.iris.providers.cli_program.os.path.isfile", side_effect=is_file):
        assert resolve_cli_program("sample-tool", env, windows=True) == good
    assert seen
    assert all(
        candidate.startswith(("C:\\missing\\", "C:\\good\\")) for candidate in seen
    )


def test_windows_explicit_path_and_missing_program():
    """Explicit Windows paths pass through and missing stems raise ENOENT."""
    env = {"PATH": r'.;;"C:\quoted";C:\missing', "PATHEXT": ".EXE;.CMD"}
    assert resolve_cli_program(r".\sample-tool", env, windows=True) == r".\sample-tool"
    assert resolve_cli_program(r"C:\tools\sample-tool.exe", env, windows=True) == (
        r"C:\tools\sample-tool.exe"
    )
    with patch("bili.iris.providers.cli_program.os.path.isfile", return_value=False):
        with pytest.raises(FileNotFoundError) as exc:
            resolve_cli_program("sample-tool", env, windows=True)
    assert exc.value.filename == "sample-tool"


def test_windows_root_relative_path_entry_is_skipped():
    """A root-relative folder still depends on the current drive."""
    unsafe = ntpath.join(r"\unsafe", "sample-tool.EXE")
    good = ntpath.join(r"C:\good", "sample-tool.EXE")
    env = {"PATH": r"\unsafe;C:\good", "PATHEXT": ".EXE"}
    with patch(
        "bili.iris.providers.cli_program.os.path.isfile",
        side_effect=lambda candidate: candidate in (unsafe, good),
    ):
        assert resolve_cli_program("sample-tool", env, windows=True) == good
