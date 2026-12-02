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
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
        os.replace(temporary, path)
    except OSError:
        try:
            temporary.unlink()
        except OSError:
            pass
        return False
    return True
