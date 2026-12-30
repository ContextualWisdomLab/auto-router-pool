"""Headroom compression instances balanced by Traefik's file provider.

LiteLLM's ``headroom`` guardrail posts every eligible request to one
``api_base``; on this stack that name resolves to a Traefik entrypoint whose
``headroom`` service lists the Headroom instances. The Traefik dynamic file is
therefore the inventory: hosts live there (and on the hosts themselves), never
in this module. Two jobs:

* ``check`` reads the inventory, asks every listed instance and the entrypoint
  for ``/health``, and, given Traefik's access log, counts which backend served
  each request. A listed instance that answers health but receives nothing while
  its siblings are busy is reported, because "registered" is not "balanced".
* ``set_servers`` rewrites only the ``url`` lines of the service's server list,
  keeping every comment and key around them. Rollback to the single-host setup
  is the same call with the loopback subset the check reports
  (``rollback_servers``). A server that is being added must answer ``/health``
  first; removing one never depends on it answering.

``/v1/compress`` is a pure function of its body, so any instance may serve any
request. ``/v1/retrieve`` is loopback-only in Headroom 0.43 (no proxy token is
configured), so it does not answer through Traefik from any instance; this is
reported, not worked around.
"""

from __future__ import annotations

import fcntl
import http.client
import ipaddress
import json
import os
import re
import shutil
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

_KEY = re.compile(r"^(?P<indent>\s*)(?P<item>-\s+)?(?P<key>[A-Za-z0-9_.-]+):\s*(?P<value>.*?)\s*$")
# Traefik common log format ends with: "<router>" "<backend url>" <duration>ms
_ACCESS = re.compile(r'"(?P<router>[^"]+)" "(?P<backend>[^"]+)" \d+ms\s*$')
# A configured server that got nothing while the busiest sibling served at
# least this many requests is idle, not merely unlucky.
IDLE_EVIDENCE = 20


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def _strip_comment(value: str) -> str:
    """Remove an inline YAML comment from a scalar value.

    YAML starts a comment at a ``#`` that follows whitespace, outside a quoted
    scalar. A ``#`` inside quotes, or glued to the text before it (``/page#frag``),
    belongs to the value.
    """
    text = value.strip()
    quote = text[:1] if text[:1] in ("'", '"') else ""
    index = 1 if quote else 0
    while index < len(text):
        char = text[index]
        if quote:
            if char == "\\" and quote == '"':
                index += 1
            elif char == quote:
                quote = ""
        elif char == "#" and (index == 0 or text[index - 1].isspace()):
            return text[:index].rstrip()
        index += 1
    return text


def _walk(text: str):
    """Yield ``(line_index, indent, path, value)`` for each ``key: value`` line.

    A minimal reader for the block-style YAML Traefik's file provider uses; it
    keeps line numbers so a rewrite can preserve everything it did not touch.

    A compact same-indent sequence (``- url:`` at the same indent as its
    ``servers:`` key) is treated as children of that key: a key whose value is
    still pending (empty, i.e. a block follows) is kept as the parent instead of
    being popped as a completed sibling. A completed sibling (a scalar value)
    at the same indent is popped, so an interleaved line such as ``weight: 1``
    breaks contiguity of the server list.
    """
    stack: list[tuple[int, str, bool]] = []  # (key_indent, key, pending)
    for index, line in enumerate(text.splitlines()):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _KEY.match(line)
        if not match:
            continue
        indent = len(match["indent"])
        key_indent = indent + (len(match["item"]) if match["item"] else 0)
        is_item = bool(match["item"])
        # A sequence item closes parents by its raw (dash) indent; a plain key
        # closes by its key indent (position after the key name).
        close_threshold = indent if is_item else key_indent
        # The comment goes first: quotes only close a value that ends at the
        # closing quote, and a ``key:  # note`` line still opens a block.
        value = _unquote(_strip_comment(match["value"]))
        pending = value == ""
        # Close strictly deeper keys first.
        while stack and stack[-1][0] > close_threshold:
            stack.pop()
        # Same level: pop completed siblings, but keep a pending sequence
        # parent (compact same-indent sequence) as the parent of this item.
        while stack and stack[-1][0] == close_threshold:
            top = stack[-1]
            if is_item and top[0] == close_threshold and top[2]:
                break
            stack.pop()
        path = tuple(key for _, key, _ in stack) + (match["key"],)
        yield index, key_indent, path, value
        stack.append((key_indent, match["key"], pending))


def _service_path(service: str) -> tuple[str, ...]:
    return ("http", "services", service, "loadBalancer")


def server_lines(text: str, service: str) -> list[tuple[int, str]]:
    """``(line_index, url)`` of every server of ``service`` in the dynamic file.

    ``_walk`` already removed the comment and the quotes, so
    ``- url: "http://...:8687"  # old host`` is ``http://...:8687`` for health
    checks and URL comparison.
    """
    target = _service_path(service) + ("servers", "url")
    return [(index, value) for index, _, path, value in _walk(text) if path == target]


def servers(text: str, service: str) -> list[str]:
    return [url for _, url in server_lines(text, service)]


def health_check_path(text: str, service: str) -> str | None:
    target = _service_path(service) + ("healthCheck", "path")
    return next((value for _, _, path, value in _walk(text) if path == target), None)


def entrypoint_url(static_text: str, name: str) -> str | None:
    """``http://<address>`` of a Traefik entrypoint from the static config."""
    address = next(
        (value for _, _, path, value in _walk(static_text) if path == ("entryPoints", name, "address")),
        None,
    )
    if not address:
        return None
    host, _, port = address.rpartition(":")
    return f"http://{host or '127.0.0.1'}:{port}"


def is_loopback(url: str) -> bool:
    host = urlsplit(url).hostname or ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def set_servers(text: str, service: str, urls: list[str]) -> str:
    """Replace the server list of ``service``, keeping every other line as is.

    A server that stays keeps its own line, comment included; only a server that
    is added gets a new ``- url:`` line, and a removed server's line (and comment)
    leaves with it. A list whose items do not each start with ``- url:`` on one
    line (a bare ``-`` followed by ``url:``) is refused: rewriting its ``url:``
    line as ``- url:`` would nest the item one level deeper.
    """
    if not urls:
        raise ValueError("a load balancer needs at least one server")
    found = server_lines(text, service)
    if not found:
        raise ValueError(f"service {service!r} has no servers list to rewrite")
    indices = [index for index, _ in found]
    if indices != list(range(indices[0], indices[0] + len(indices))):
        raise ValueError(f"servers of {service!r} are not contiguous; edit the file by hand")
    lines = text.splitlines(keepends=True)
    for index in indices:
        match = _KEY.match(lines[index])
        if not match or not match["item"]:
            raise ValueError(f"servers of {service!r} are not one '- url:' line each; edit the file by hand")
    first = lines[indices[0]]
    prefix = first[: len(first) - len(first.lstrip())]
    # Replaced lines use the file's own terminator; the last one keeps whatever
    # the old last server line had (nothing at end of file).
    eol = "\r\n" if first.endswith("\r\n") else "\n"
    ending = lines[indices[-1]][len(lines[indices[-1]].rstrip("\r\n")):]
    kept = {url: lines[index].rstrip("\r\n") for index, url in found}
    replacement = [kept.get(url, f'{prefix}- url: "{url}"') + eol for url in urls]
    replacement[-1] = replacement[-1][: -len(eol)] + ending
    lines[indices[0]: indices[-1] + 1] = replacement
    return "".join(lines)


def access_split(lines, router: str) -> Counter:
    """Requests per backend for ``router`` in a Traefik access log."""
    split: Counter = Counter()
    for line in lines:
        match = _ACCESS.search(line)
        if match and match["router"] == router:
            split[match["backend"]] += 1
    return split


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def fetch_health(url: str, path: str = "/health", timeout: float = 10.0) -> dict:
    """``{"status": code, "body": json|None, "error": str|None}`` for one health probe.

    Redirects are not followed: the listed address must answer for itself, so a
    3xx is reported as ``http_3xx`` and is not healthy.
    """
    try:
        with urllib.request.build_opener(_NoRedirect).open(url.rstrip("/") + path, timeout=timeout) as response:
            raw = response.read()
            status = response.status
    except urllib.error.HTTPError as error:
        error.close()
        return {"status": error.code, "body": None, "error": f"http_{error.code}"}
    except (OSError, ValueError, http.client.HTTPException) as error:
        return {"status": None, "body": None, "error": type(error).__name__}
    try:
        body = json.loads(raw)
    except ValueError:
        body = None
    return {"status": status, "body": body, "error": None}


def _healthy(probe: dict) -> bool:
    body = probe.get("body")
    if not isinstance(body, dict):
        return False
    return probe.get("status") == 200 and body.get("status") == "healthy" and body.get("ready") is True


def check(text: str, service: str, entrypoint: str | None, fetch=None,
          access_lines=None, router: str | None = None) -> dict:
    """Health of every listed instance and the entrypoint, plus the measured split."""
    fetch = fetch or fetch_health
    path = health_check_path(text, service)
    listed = servers(text, service)
    problems: list[str] = []
    if not listed:
        problems.append("no_servers")
    if not path:
        problems.append("no_health_check")
    instances = []
    for url in listed:
        probe = fetch(url, path or "/health")
        body = probe.get("body")
        version = body.get("version") if isinstance(body, dict) else None
        healthy = _healthy(probe)
        instances.append({
            "url": url,
            "healthy": healthy,
            "version": version if isinstance(version, str) else None,
            "error": probe.get("error"),
        })
        if not healthy:
            problems.append(f"server_unhealthy:{url}")
    versions = {item["version"] for item in instances if item["healthy"]}
    if len(versions) > 1:
        problems.append("version_mismatch")
    report: dict = {
        "service": service,
        "health_check": path,
        "servers": instances,
        "hosts": sorted({urlsplit(url).hostname or "" for url in listed}),
        "rollback_servers": [url for url in listed if is_loopback(url)],
    }
    if entrypoint:
        probe = fetch(entrypoint, path or "/health")
        report["entrypoint"] = {"url": entrypoint, "healthy": _healthy(probe), "error": probe.get("error")}
        if not report["entrypoint"]["healthy"]:
            problems.append("entrypoint_unhealthy")
    else:
        problems.append("entrypoint_unknown")
    if access_lines is not None:
        split = access_split(access_lines, router or f"{service}@file")
        total = sum(split.values())
        report["split"] = {
            "requests": total,
            "by_backend": {url: split.get(url, 0) for url in listed},
            "unlisted_backends": {url: n for url, n in split.items() if url not in listed},
        }
        if split and max(split.values()) >= IDLE_EVIDENCE:
            problems += [f"server_without_traffic:{url}" for url in listed if not split.get(url)]
    report["problems"] = problems
    report["ok"] = not problems
    return report


def _read(path: Path) -> str:
    """The file's text with its line terminators untouched."""
    with open(path, newline="") as stream:
        return stream.read()


def write(path: Path, text: str, now: datetime | None = None) -> Path:
    """Back up ``path`` beside itself, then replace it atomically. Returns the backup.

    The backup is created exclusively: two applies in the same second each keep
    their own pre-change copy, because the older one may be the only record of the
    inventory before the first change.
    """
    # A symlinked inventory (the Traefik file is often one) must stay a
    # symlink: replacing the link itself with a plain file silently detaches
    # the applied list from the file Traefik actually watches. Write through
    # to the target, with the backup beside the target.
    if path.is_symlink():
        path = path.resolve()
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    base = f"{path.name}.bak-headroom-{stamp}"
    backup = path.with_name(base)
    attempt = 0
    while True:
        try:
            with open(backup, "xb") as target, open(path, "rb") as source:
                shutil.copyfileobj(source, target)
            break
        except FileExistsError:
            attempt += 1
            backup = path.with_name(f"{base}-{attempt}")
    shutil.copystat(path, backup)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(handle, "w", newline="") as stream:
            stream.write(text)
        shutil.copymode(path, temporary)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return backup


def plan_servers(text: str, service: str, urls: list[str], fetch=None) -> dict:
    """Preview a server-list change; an added server must answer health first."""
    fetch = fetch or fetch_health
    current = servers(text, service)
    path = health_check_path(text, service) or "/health"
    added = [url for url in urls if url not in current]
    refused = [url for url in added if not _healthy(fetch(url, path))]
    return {
        "service": service,
        "before": current,
        "after": urls,
        "added": added,
        "removed": [url for url in current if url not in urls],
        "refused": refused,
    }


def run(args) -> int:
    """CLI entry for ``--headroom-check`` and ``--headroom-servers``."""
    source = args.traefik_dynamic or os.environ.get("HEADROOM_TRAEFIK_DYNAMIC")
    if not source:
        print(json.dumps({"error": "missing environment", "names": ["HEADROOM_TRAEFIK_DYNAMIC"]}))
        return 1
    dynamic = Path(source).expanduser()
    if args.headroom_servers is None or not args.apply:
        return _run(args, dynamic)
    # The lock sits beside the file it guards: callers with different state
    # directories still write one inventory. It is held from before the read, so
    # no apply plans from a list another apply is replacing.
    target = dynamic.resolve()
    with open(target.with_name(target.name + ".headroom.lock"), "a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print(json.dumps({"skipped": "locked", "job": "headroom_servers"}))
            return 0
        return _run(args, dynamic)


def _run(args, dynamic: Path) -> int:
    text = _read(dynamic)
    service = args.headroom_service
    entrypoint = args.headroom_entrypoint or os.environ.get("HEADROOM_ENTRYPOINT")
    static = dynamic.with_name("traefik.yml")
    if not entrypoint and static.exists():
        entrypoint = entrypoint_url(static.read_text(), service)

    if args.headroom_servers is not None:
        urls = [_strip_comment(url.strip()) for url in args.headroom_servers.split(",") if url.strip()]
        try:
            plan = plan_servers(text, service, urls)
            updated = set_servers(text, service, urls)
        except ValueError as error:
            print(json.dumps({"error": str(error)}))
            return 1
        if plan["refused"]:
            print(json.dumps({"headroom_servers": plan, "error": "added server is not healthy"}, indent=2))
            return 1
        plan["applied"] = bool(args.apply and updated != text)
        if plan["applied"]:
            plan["backup"] = str(write(dynamic, updated))
            readback = servers(_read(dynamic), service)
            plan["readback"] = readback == urls
            if not plan["readback"]:
                print(json.dumps({"headroom_servers": plan, "error": "readback mismatch"}, indent=2))
                return 1
            # Traefik's file watcher reloads asynchronously; give it a moment
            # before judging the entrypoint. A healthy entrypoint does not show
            # which list is active (the old one answers too), and no Traefik API
            # is exposed here to ask, so adoption is reported as unproven.
            plan["traefik_adoption"] = "unverified"
            time.sleep(args.headroom_settle)
            text = _read(dynamic)
        print(json.dumps({"headroom_servers": plan}, indent=2))
        if not args.apply:
            return 0

    access_lines = None
    if args.headroom_access_log:
        if args.headroom_access_log == "-":
            import sys

            access_lines = sys.stdin
        else:
            access_lines = Path(args.headroom_access_log).read_text(errors="replace").splitlines()
    report = check(text, service, entrypoint, access_lines=access_lines)
    print(json.dumps({"headroom": report}, indent=2))
    return 0 if report["ok"] else 1
