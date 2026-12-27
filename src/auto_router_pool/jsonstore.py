"""Small JSON files this package keeps on disk, read and replaced safely.

State, the removal ledger and the score caches are written by one process and
read by the next tick. A plain ``write_text`` that is interrupted leaves half a
document: the reader then sees a parse error, and a caller that treats it as
empty forgets what it recorded. ``write_atomic`` writes beside the target and
renames, so a reader sees either the old file or the new one.
"""

from __future__ import annotations

import json
import os
import secrets
import stat
from pathlib import Path


def read(path: Path, default=None):
    """The parsed file, or ``default`` when it is missing or unreadable."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def write_atomic(path: Path, data) -> bool:
    """Replace ``path`` atomically, reporting whether the write was confirmed.

    On POSIX, sync the containing directory after replacing the file. If that
    sync fails, return ``False`` even though the new file may already be
    visible. Other platforms get atomic replacement but no directory-sync
    guarantee. This does not sync newly created ancestors of the directory.
    """
    path = Path(path)
    mode = None
    try:
        info = path.stat()
    except FileNotFoundError:
        pass
    except OSError:
        return False
    else:
        mode = stat.S_IMODE(info.st_mode)
    for _ in range(10):
        temporary = path.with_name(f"{path.name}.{secrets.token_hex(8)}.tmp")
        try:
            fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
            break
        except FileExistsError:
            continue
        except OSError:
            return False
    else:
        return False
    try:
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                if mode is not None:
                    os.chmod(temporary, mode)
                json.dump(data, handle, indent=1, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
            if os.name == "posix":
                directory = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
        finally:
            temporary.unlink(missing_ok=True)
    except OSError:
        return False
    return True
