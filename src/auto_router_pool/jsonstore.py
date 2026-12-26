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
import tempfile
from pathlib import Path


def read(path: Path, default=None):
    """The parsed file, or ``default`` when it is missing or unreadable."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def write_atomic(path: Path, data) -> bool:
    """Replace ``path`` with ``data`` in one step; ``False`` if it could not."""
    path = Path(path)
    try:
        fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle, indent=1, sort_keys=True)
                handle.write("\n")
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)
    except OSError:
        return False
    return True
