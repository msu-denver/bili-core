"""Resolve CLI provider programs without searching working directories."""

import errno
import ntpath
import os
from typing import Mapping, Optional


def resolve_cli_program(
    program: str, env: Mapping[str, str], *, windows: Optional[bool] = None
) -> str:
    """Resolve a bare program from absolute PATH directories at call time.

    Paths containing a folder are explicit and pass through unchanged. On
    Windows, PATHEXT also finds ``.cmd`` and ``.bat`` files by a bare stem;
    a bare stem passed directly to ``subprocess`` could not start those files.
    An unresolved bare name raises the same ``FileNotFoundError`` that process
    creation raises. An empty program passes through for the OS to reject.
    """
    if windows is None:
        windows = os.name == "nt"
    path = ntpath if windows else os.path
    if not program or path.dirname(program):
        return program

    if windows and not ntpath.splitext(program)[1]:
        extensions = env.get("PATHEXT", ".COM;.EXE;.BAT;.CMD").split(";")
        names = [program + ext for ext in extensions if ext]
    else:
        names = [program]

    for folder in env.get("PATH", "").split(";" if windows else os.pathsep):
        # A Windows root-relative path uses the process's current drive.
        if not path.isabs(folder) or (windows and not ntpath.splitdrive(folder)[0]):
            continue
        for name in names:
            candidate = path.join(folder, name)
            if os.path.isfile(candidate) and (windows or os.access(candidate, os.X_OK)):
                return candidate

    raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), program)
