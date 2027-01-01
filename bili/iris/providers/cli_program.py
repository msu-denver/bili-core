"""Resolve CLI provider programs without searching working directories."""

import errno
import ntpath
import os
from typing import Mapping, Optional


def resolve_cli_program(
    program: str, env: Mapping[str, str], *, windows: Optional[bool] = None
) -> str:
    """Resolve a bare program from absolute PATH directories at call time.

    Paths containing a folder are explicit and pass through unchanged, except
    Windows drive-relative paths, which depend on a drive's current folder.
    That includes an explicit batch file, whose arguments Windows hands to the
    command shell, so a caller must not name one for a prompt it does not trust.
    Windows lookup tries ``.exe`` and then ``.com`` unless the name already
    ends in one of those suffixes. A bare name that finds only a batch file
    raises ``FileNotFoundError``:
    starting it would pass prompt text through the command shell without
    argument escaping. An unresolved bare name raises ``FileNotFoundError``.
    An empty program passes through for the OS to reject.
    """
    if windows is None:
        windows = os.name == "nt"
    path = ntpath if windows else os.path
    if windows and ntpath.splitdrive(program)[0] and not ntpath.isabs(program):
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), program)
    if not program or path.dirname(program):
        return program

    if windows:
        suffix = ntpath.splitext(program)[1].lower()
        if suffix in (".exe", ".com"):
            executable_names = [program]
        else:
            executable_names = [program + ".exe", program + ".com"]
        batch_names = [program + ".bat", program + ".cmd"]
        if suffix in (".bat", ".cmd"):
            batch_names.insert(0, program)
    else:
        executable_names = [program]

    batch_found = False
    for folder in env.get("PATH", "").split(";" if windows else os.pathsep):
        # A Windows root-relative path uses the process's current drive.
        if not path.isabs(folder) or (windows and not ntpath.splitdrive(folder)[0]):
            continue
        for name in executable_names:
            candidate = path.join(folder, name)
            if os.path.isfile(candidate) and (windows or os.access(candidate, os.X_OK)):
                return candidate
        if windows:
            for name in batch_names:
                if os.path.isfile(path.join(folder, name)):
                    batch_found = True

    if batch_found:
        raise FileNotFoundError(
            errno.ENOENT,
            "A batch file of that name was found but is not started because the "
            "prompt would pass through the command shell; install or name the "
            "tool's .exe. A full path to the batch file has the same risk",
            program,
        )
    raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), program)
