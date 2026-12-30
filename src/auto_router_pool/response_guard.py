"""Install and register the refusal/empty-response guard.

The guard itself lives in ``response_guard_callback.py`` and is copied
verbatim into the gateway's mounted ``advisor_boundary.py`` between the
markers below.  That file is the one callback module the LiteLLM
containers mount, so it is the active path; a guard that only exists in
this package would never run.  Registration preserves every existing
callback name read back from ``/get/config/callbacks`` and appends
``advisor_boundary.response_guard`` once.

Installing or updating the copied source does not reload running
LiteLLM replicas.  The report says ``restart_required`` whenever the
file changed so the operator (or the deployment step) recreates them;
registration alone is read back from the gateway config.
"""

from __future__ import annotations

import os
import secrets
import stat
from pathlib import Path

BEGIN = "# BEGIN auto-router-pool response guard"
END = "# END auto-router-pool response guard"
CALLBACK_NAME = "advisor_boundary.response_guard"
CALLBACK_SOURCE = Path(__file__).with_name("response_guard_callback.py")


def _block(source: str) -> str:
    return f"{BEGIN}\n{source.rstrip()}\n{END}\n"


def _spliced(current: str, source: str) -> str:
    block = _block(source)
    start = current.find(BEGIN)
    end = current.find(END)
    if start != -1 and end != -1 and end > start:
        end_line = current.find("\n", end)
        end_line = len(current) if end_line == -1 else end_line + 1
        return current[:start] + block + current[end_line:]
    separator = "" if not current or current.endswith("\n\n") else "\n"
    return current + separator + block


def _write_atomic(path: Path, text: str) -> bool:
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
    except OSError:
        return False
    temporary = None
    for _ in range(10):
        candidate = path.with_name(f"{path.name}.{secrets.token_hex(8)}.tmp")
        try:
            fd = os.open(candidate, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
        except FileExistsError:
            continue
        except OSError:
            return False
        temporary = candidate
        break
    if temporary is None:
        return False
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            os.chmod(temporary, mode)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        if os.name == "posix":
            directory = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    except OSError:
        return False
    finally:
        temporary.unlink(missing_ok=True)
    return True


def _callback_names(client) -> list[str] | None:
    state = client.get("/get/config/callbacks")
    if not isinstance(state, dict) or state.get("error_status") is not None:
        return None
    names = []
    for entry in state.get("callbacks") or []:
        name = entry.get("name") if isinstance(entry, dict) else entry
        if isinstance(name, str) and name and name not in names:
            names.append(name)
    return names


def ensure_response_guard(client, home, apply: bool = False) -> dict:
    """Copy the guard into advisor_boundary.py and register its callback.

    Fail closed: an unreadable advisor file, an unreadable callback list
    or a failed write is reported as an error and nothing is registered
    on a guess.  A missing advisor file means this gateway does not use
    the mounted callback module, so the pass is skipped rather than
    creating a file no container reads.
    """
    advisor = Path(home) / "advisor_boundary.py"
    if not advisor.exists():
        return {"skipped": "advisor_boundary_missing", "written": False}
    try:
        current = advisor.read_text(encoding="utf-8")
        source = CALLBACK_SOURCE.read_text(encoding="utf-8")
    except OSError as error:
        return {"error": f"read_failed:{type(error).__name__}", "written": False}
    updated = _spliced(current, source)
    file_changed = updated != current
    names = _callback_names(client)
    if names is None:
        return {"error": "callbacks_unreadable", "written": False,
                "file_changed": file_changed}
    registration_changed = CALLBACK_NAME not in names
    report = {
        "file_changed": file_changed,
        "registration_changed": registration_changed,
        "restart_required": file_changed,
        "written": False,
    }
    if not apply:
        return report
    if file_changed and not _write_atomic(advisor, updated):
        return {**report, "error": "advisor_write_failed"}
    if registration_changed:
        result = client.post(
            "/config/update",
            {"litellm_settings": {"callbacks": [*names, CALLBACK_NAME]}},
        )
        if not isinstance(result, dict) or result.get("error_status") is not None:
            status = result.get("error_status") if isinstance(result, dict) else "invalid"
            return {**report, "error": f"registration_failed:{status}"}
        readback = _callback_names(client)
        if readback is None or CALLBACK_NAME not in readback:
            return {**report, "error": "registration_unverified"}
    report["written"] = file_changed or registration_changed
    return report
