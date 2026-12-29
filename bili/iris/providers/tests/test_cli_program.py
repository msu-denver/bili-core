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


def _windows_file_probe(*files):
    """Record Windows candidate checks against case-insensitive file names."""
    seen = []
    existing = {file.lower() for file in files}

    def is_file(candidate):
        seen.append(candidate)
        return candidate.lower() in existing

    return seen, is_file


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


@pytest.mark.parametrize("extension", [".exe", ".com"])
def test_windows_lookup_skips_unsafe_entries(extension):
    """Windows lookup uses only absolute folders and executable suffixes."""
    good = ntpath.join(r"C:\good", "sample-tool" + extension)
    seen = []

    def is_file(candidate):
        seen.append(candidate)
        return candidate == good

    env = {
        "PATH": r'.;;~/bin;"C:\quoted";C:\missing;C:\good;',
    }
    with patch("bili.iris.providers.cli_program.os.path.isfile", side_effect=is_file):
        assert resolve_cli_program("sample-tool", env, windows=True) == good
    assert seen
    assert all(
        candidate.startswith(("C:\\missing\\", "C:\\good\\")) for candidate in seen
    )


@pytest.mark.parametrize("extension", [".bat", ".cmd", ".CMD"])
def test_windows_batch_only_is_refused(extension):
    """A bare name cannot start a batch file, regardless of extension case."""
    batch = ntpath.join(r"C:\tools", "sample-tool" + extension)
    seen, is_file = _windows_file_probe(batch)
    env = {"PATH": r"C:\tools", "PATHEXT": ".EXE;.BAT;.CMD;.COM"}
    with patch("bili.iris.providers.cli_program.os.path.isfile", side_effect=is_file):
        with pytest.raises(FileNotFoundError) as exc:
            resolve_cli_program("sample-tool", env, windows=True)
    assert seen
    assert exc.value.filename == "sample-tool"
    assert "batch file" in str(exc.value)
    assert "prompt" in str(exc.value)
    assert "command shell" in str(exc.value)
    assert "tool's .exe" in str(exc.value)
    assert "same risk" in str(exc.value)


def test_windows_extensionless_file_is_simply_not_found():
    """A file without an extension is not a program, nor a batch file."""
    seen, is_file = _windows_file_probe(ntpath.join(r"C:\tools", "sample-tool"))
    with patch("bili.iris.providers.cli_program.os.path.isfile", is_file):
        with pytest.raises(FileNotFoundError) as exc:
            resolve_cli_program("sample-tool", {"PATH": r"C:\tools"}, windows=True)
    assert seen
    assert "batch file" not in str(exc.value)


def test_windows_executable_after_batch_is_selected():
    """A batch file in an earlier PATH folder does not hide an executable."""
    batch = ntpath.join(r"C:\early", "sample-tool.CMD")
    executable = ntpath.join(r"C:\later", "sample-tool.exe")
    seen, is_file = _windows_file_probe(batch, executable)
    env = {"PATH": r"C:\early;C:\later", "PATHEXT": ".CMD;.EXE"}
    with patch("bili.iris.providers.cli_program.os.path.isfile", side_effect=is_file):
        assert resolve_cli_program("sample-tool", env, windows=True) == executable
    assert any(candidate.lower() == batch.lower() for candidate in seen)


def test_windows_dotted_name_gets_executable_suffix():
    """A version dot is not a Windows executable extension."""
    executable = ntpath.join(r"C:\tools", "python3.11.exe")
    seen, is_file = _windows_file_probe(executable)
    env = {"PATH": r"C:\tools", "PATHEXT": ".EXE;.COM"}
    with patch("bili.iris.providers.cli_program.os.path.isfile", side_effect=is_file):
        assert resolve_cli_program("python3.11", env, windows=True) == executable
    assert executable in seen


def test_windows_bare_batch_extension_is_refused():
    """Naming the batch extension does not make a bare path explicit."""
    batch = ntpath.join(r"C:\tools", "sample-tool.cmd")
    env = {"PATH": r"C:\tools", "PATHEXT": ".EXE;.CMD"}
    _, is_file = _windows_file_probe(batch)
    with patch(
        "bili.iris.providers.cli_program.os.path.isfile",
        side_effect=is_file,
    ):
        with pytest.raises(FileNotFoundError, match="batch file"):
            resolve_cli_program("sample-tool.cmd", env, windows=True)


def test_windows_batch_suffix_can_name_an_executable():
    """A dotted bare name can still find its executable suffix."""
    batch = ntpath.join(r"C:\tools", "sample-tool.cmd")
    executable = ntpath.join(r"C:\tools", "sample-tool.cmd.exe")
    _, is_file = _windows_file_probe(batch, executable)
    env = {"PATH": r"C:\tools", "PATHEXT": ".CMD;.EXE"}
    with patch("bili.iris.providers.cli_program.os.path.isfile", side_effect=is_file):
        assert resolve_cli_program("sample-tool.cmd", env, windows=True) == executable


def test_direct_invoke_propagates_batch_refusal(monkeypatch):
    """A CLI caller receives the resolver's FileNotFoundError unchanged."""
    executable = ntpath.join(r"C:\tools", "sample-tool.CMD")
    monkeypatch.setenv("PATH", r"C:\tools")
    monkeypatch.setenv("PATHEXT", ".CMD")
    resolver = resolve_cli_program
    seen, is_file = _windows_file_probe(executable)
    with (
        patch(
            "bili.iris.providers.cli_program.os.path.isfile",
            side_effect=is_file,
        ),
        patch(
            "bili.iris.providers.cli_provider.resolve_cli_program",
            side_effect=lambda program, env: resolver(program, env, windows=True),
        ),
        patch("bili.iris.providers.cli_provider.subprocess.run") as run,
    ):
        with pytest.raises(FileNotFoundError) as expected:
            resolver("sample-tool", os.environ, windows=True)
        previous_checks = len(seen)
        with pytest.raises(FileNotFoundError) as exc:
            CliProvider().load(command=["sample-tool"]).invoke(
                [HumanMessage(content="a & b")]
            )
    run.assert_not_called()
    assert len(seen) > previous_checks
    assert str(exc.value) == str(expected.value)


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
    unsafe = ntpath.join(r"\unsafe", "sample-tool.exe")
    good = ntpath.join(r"C:\good", "sample-tool.exe")
    env = {"PATH": r"\unsafe;C:\good", "PATHEXT": ".EXE"}
    with patch(
        "bili.iris.providers.cli_program.os.path.isfile",
        side_effect=lambda candidate: candidate in (unsafe, good),
    ):
        assert resolve_cli_program("sample-tool", env, windows=True) == good


@pytest.mark.parametrize("pathext", [None, "", ".CMD; .EXE "])
def test_windows_executable_lookup_ignores_pathext(pathext):
    """Executable suffixes do not depend on process extension settings."""
    executable = ntpath.join(r"C:\tools", "sample-tool.exe")
    seen, is_file = _windows_file_probe(executable)
    env = {"PATH": r"C:\tools"}
    if pathext is not None:
        env["PATHEXT"] = pathext
    with patch("bili.iris.providers.cli_program.os.path.isfile", side_effect=is_file):
        assert resolve_cli_program("sample-tool", env, windows=True) == executable
    assert executable in seen


def test_windows_given_executable_suffix_is_not_appended_again():
    """An executable name with a suffix is looked up as supplied."""
    executable = ntpath.join(r"C:\tools", "sample-tool.exe")
    seen, is_file = _windows_file_probe(executable)
    with patch("bili.iris.providers.cli_program.os.path.isfile", side_effect=is_file):
        assert (
            resolve_cli_program("sample-tool.exe", {"PATH": r"C:\tools"}, windows=True)
            == executable
        )
    assert seen == [executable]


@pytest.mark.parametrize("program", [".", ".."])
def test_windows_dot_names_never_select_a_directory(program):
    """Dot names can only be selected through a real executable suffix."""
    seen, is_file = _windows_file_probe(ntpath.join(r"C:\tools", program))
    with patch("bili.iris.providers.cli_program.os.path.isfile", side_effect=is_file):
        with pytest.raises(FileNotFoundError):
            resolve_cli_program(program, {"PATH": r"C:\tools"}, windows=True)
    assert ntpath.join(r"C:\tools", program) not in seen


@pytest.mark.parametrize("program", ["C:tool", "C:tool.bat"])
def test_windows_drive_relative_program_is_not_started(program):
    """Drive-relative names must not inherit that drive's current folder."""
    with patch("bili.iris.providers.cli_program.os.path.isfile") as is_file:
        with pytest.raises(FileNotFoundError) as exc:
            resolve_cli_program(program, {"PATH": r"C:\tools"}, windows=True)
    is_file.assert_not_called()
    assert exc.value.filename == program
