"""A CycloneDX inventory of what the pool actually runs on, plus a hash gate.

The pool's dependency surface is small on purpose: one solver, one translator of
measurements. That is only a supply-chain property if it can be *shown*, so this
module emits a CycloneDX 1.5 document from the installed distributions and
cross-checks every one of them against the pins in ``uv.lock``.

``check`` is the gate: a package installed outside the lock, or a lock entry
without a hash, exits non-zero. A repository user therefore gets an inventory
they can attach to a review and a build that fails when the two disagree.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib  # type: ignore[import-not-found]
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any, cast

SCHEMA = "http://cyclonedx.org/schema/bom-1.5.schema.json"
_LOCK_PACKAGE = re.compile(r"^\[\[package\]\]$")


@dataclass
class Component:
    """Pinned Python dependency identity with optional license and SHA-256 evidence."""
    name: str
    version: str
    license: str = ""
    hashes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        """One CycloneDX component, omitting the parts an inventory may not have."""
        entry: dict[str, Any] = {
            "type": "library",
            "name": self.name,
            "version": self.version,
            "purl": f"pkg:pypi/{self.name}@{self.version}",
        }
        if self.license:
            entry["licenses"] = [{"license": {"id": self.license}}]
        if self.hashes:
            entry["hashes"] = [{"alg": "SHA-256", "content": h} for h in self.hashes]
        return entry


def _license_of(dist: metadata.Distribution) -> str:
    """The declared SPDX id, or the classifier it implies."""
    metadata_map = cast(Any, dist.metadata)
    declared = metadata_map.get("License-Expression") or ""
    if declared:
        return str(declared).strip()
    for classifier in metadata_map.get_all("Classifier") or []:
        if classifier.startswith("License :: OSI Approved ::"):
            return classifier.rsplit(" :: ", 1)[-1].strip()
    legacy = str(metadata_map.get("License") or "").strip()
    # A classifier or a full licence text is not an id; only a short single token
    # is passed through, and everything else is left to the reader.
    return legacy if 0 < len(legacy) <= 24 and " " not in legacy else ""


def installed() -> list[Component]:
    """Every installed distribution, as the environment says it is."""
    components: dict[tuple[str, str], Component] = {}
    for dist in metadata.distributions():
        metadata_map = cast(Any, dist.metadata)
        name = metadata_map.get("Name")
        if not name:
            continue
        key = (name.lower(), dist.version or "")
        # The same distribution can be listed twice (an editable install next to
        # its metadata); the inventory names it once.
        components.setdefault(key, Component(key[0], key[1], _license_of(dist)))
    return sorted(components.values(), key=lambda component: component.name)


def lock_hashes(lock: Path) -> dict[str, list[str]]:
    """``{name: [sha256, ...]}`` for the wheels and sdists pinned in ``uv.lock``."""
    data = tomllib.loads(lock.read_text())
    hashes: dict[str, list[str]] = {}
    for package in data.get("package") or []:
        name = str(package.get("name") or "").lower()
        sdist = package.get("sdist") or {}
        digests = [sdist["hash"].removeprefix("sha256:")] if sdist.get("hash") else []
        digests += [
            wheel.get("hash", "").removeprefix("sha256:")
            for wheel in package.get("wheels") or []
        ]
        if name and digests:
            hashes[name] = [digest for digest in digests if digest]
    return hashes


def build(home: Path | None = None, components: list[Component] | None = None) -> dict:
    """A CycloneDX 1.5 document for the environment, hashes filled from the lock."""
    root = Path(home or Path(__file__).resolve().parents[2])
    pins = lock_hashes(root / "uv.lock") if (root / "uv.lock").exists() else {}
    parts = components if components is not None else installed()
    for part in parts:
        part.hashes = pins.get(part.name, [])
    body: dict[str, Any] = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "$schema": SCHEMA,
        "version": 1,
        "metadata": {
            "tools": [{"vendor": "auto-router-pool", "name": "sbom", "version": "1"}],
            "component": {
                "type": "application",
                "name": "auto-router-pool",
                "version": _project_version(root),
            },
        },
        "components": [part.as_dict() for part in parts],
    }
    # A stable serial makes two runs over an unchanged environment comparable.
    digest = hashlib.sha256(
        json.dumps(body, sort_keys=True).encode("utf-8")
    ).hexdigest()
    body["serialNumber"] = (
        "urn:uuid:"
        + f"{digest[:8]}-{digest[8:12]}-{digest[12:16]}-{digest[16:20]}-{digest[20:32]}"
    )
    return body


def _project_version(root: Path) -> str:
    """Read the project version from pyproject.toml, falling back to zero when unavailable."""
    try:
        return str(tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"])
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        return "0"


def check(bom: dict) -> list[str]:
    """Problems that make the inventory untrustworthy: an unpinned package."""
    root = ((bom.get("metadata") or {}).get("component") or {}).get("name")
    problems = []
    for component in bom.get("components") or []:
        if component["name"] == root:
            # The project is the root component, not a pinned dependency.
            continue
        if not component.get("hashes"):
            problems.append(
                f"{component['name']}@{component['version']} is not pinned in uv.lock"
            )
    return problems


def main(argv: list[str] | None = None) -> int:
    """``--check`` gates, otherwise print the document."""
    args = list(sys.argv[1:] if argv is None else argv)
    bom = build()
    if "--check" in args:
        problems = check(bom)
        for problem in problems:
            print(problem)
        print(json.dumps({"components": len(bom["components"]), "problems": len(problems)}))
        return 1 if problems else 0
    print(json.dumps(bom, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
