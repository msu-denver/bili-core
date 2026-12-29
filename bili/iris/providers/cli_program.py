"""Resolve CLI provider programs without searching working directories."""

import errno
import ntpath
import os
from typing import Mapping, Optional


def resolve_cli_program(
    program: str, env: Mapping[str, str], *, windows: Optional[bool] = None
) -> str:
    """Resolve a bare program from absolute PATH directories at call time.

    Paths containing a folder are explicit and pass through unchanged. Windows
    lookup selects only ``.exe`` and ``.com`` files from PATHEXT. A bare name
    that finds only a ``.cmd`` or ``.bat`` file raises ``FileNotFoundError``:
    starting it would pass prompt text through the command shell without
    argument escaping. An unresolved bare name raises ``FileNotFoundError``.
    An empty program passes through for the OS to reject.
    """
    if windows is None:
        windows = os.name == "nt"
    path = ntpath if windows else os.path
    if not program or path.dirname(program):
        return program

    if windows:
        suffix = ntpath.splitext(program)[1].lower()
        if suffix in (".exe", ".com"):
            names = [program]
        else:
            extensions = env.get("PATHEXT", ".COM;.EXE;.BAT;.CMD").split(";")
            names = [
                program + ext
                for ext in extensions
                if ext.lower() in (".exe", ".com", ".bat", ".cmd")
            ]
            if suffix in (".bat", ".cmd"):
                names.insert(0, program)
    else:
        names = [program]

    batch_found = False
    for folder in env.get("PATH", "").split(";" if windows else os.pathsep):
        # A Windows root-relative path uses the process's current drive.
        if not path.isabs(folder) or (windows and not ntpath.splitdrive(folder)[0]):
            continue
        for name in names:
            candidate = path.join(folder, name)
            if os.path.isfile(candidate) and (windows or os.access(candidate, os.X_OK)):
                if windows and ntpath.splitext(name)[1].lower() in (".bat", ".cmd"):
                    batch_found = True
                else:
                    return candidate

    if batch_found:
        raise FileNotFoundError(
            errno.ENOENT,
            "A batch file of that name was found but is not started because the "
            "prompt would pass through the command shell; use the tool's .exe "
            "or an explicit path",
            program,
        )
    raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), program)
