"""Read provider access through LiteLLM's stored credential boundary.

The gateway owns credential decryption. This module asks a LiteLLM container to
use one named credential and returns only the authenticated model identifiers.
No decrypted secret is placed in process arguments, output, or a model row.
"""
from __future__ import annotations

import json
import os
import subprocess
from typing import Any
from urllib.parse import urlsplit


_ALLOWED_ERROR_CATEGORIES = frozenset({
    "credential_key_unavailable",
    "credential_missing_or_ambiguous",
    "model_list_invalid",
    "provider_base_unconfigured",
    "provider_unreachable",
})
_ALLOWED_HTTP_STATUSES = frozenset({
    400,
    401,
    403,
    404,
    408,
    409,
    413,
    422,
    429,
    500,
    502,
    503,
    504,
})


def _validate_provider_base(provider_base: str) -> None:
    """Reject a configured base that cannot safely define an HTTP origin."""
    if not isinstance(provider_base, str):
        raise ValueError("provider_base_unconfigured")
    try:
        parsed = urlsplit(provider_base)
        hostname = parsed.hostname
        parsed.port
    except ValueError as error:
        raise ValueError("provider_base_unconfigured") from error
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or not hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("provider_base_unconfigured")


DISCOVERY_SCRIPT = r'''
import base64, hashlib, json, os, urllib.error, urllib.request
from urllib.parse import urlsplit, urlunsplit
import psycopg, nacl.secret

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, file_pointer, code, message, headers, new_url):
        return None

def fail(category):
    print(json.dumps({"error": category}))
    raise SystemExit(0)

def parse_base(raw):
    if not isinstance(raw, str):
        return None
    try:
        parsed = urlsplit(raw)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        return None
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.netloc
        or not hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        return None
    return parsed, hostname.lower(), port or (443 if parsed.scheme == "https" else 80)

def origin(parsed):
    return parsed[0].scheme.lower(), parsed[1].lower(), parsed[2]

name = os.environ["STORED_CREDENTIAL_NAME"]
configured_base = os.environ["STORED_CREDENTIAL_BASE"]
configured = parse_base(configured_base)
if configured is None:
    fail("provider_base_unconfigured")
url = urlsplit(os.environ["DATABASE_URL"])
with psycopg.connect(
    urlunsplit((url.scheme, url.netloc, url.path, "", "")),
    connect_timeout=5,
    options="-c statement_timeout=5000 -c default_transaction_read_only=on",
) as connection:
    rows = connection.execute(
        'SELECT credential_values FROM "LiteLLM_CredentialsTable" WHERE credential_name=%s',
        (name,),
    ).fetchall()
if len(rows) != 1:
    fail("credential_missing_or_ambiguous")
values = rows[0][0] if isinstance(rows[0][0], dict) else {}
salt = os.environ.get("LITELLM_SALT_KEY") or os.environ["LITELLM_MASTER_KEY"]
box = nacl.secret.SecretBox(hashlib.sha256(salt.encode()).digest())
def decrypt(value):
    if not isinstance(value, str):
        return value
    if value.startswith("v2:gcm:"):
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
            raw = base64.urlsafe_b64decode(value[7:])
            return AESGCM(hashlib.sha256(salt.encode()).digest()).decrypt(
                raw[:12], raw[12:], None
            ).decode()
        except Exception:
            return None
    try:
        return box.decrypt(base64.urlsafe_b64decode(value)).decode()
    except Exception:
        return value

key = decrypt(values.get("api_key"))
if not isinstance(key, str) or not key or key.startswith(("v2:gcm:", "gAAAA")):
    fail("credential_key_unavailable")
stored_base = values.get("api_base")
base_value = decrypt(stored_base) if stored_base else configured_base
stored = parse_base(base_value)
if stored is None or origin(stored) != origin(configured):
    fail("provider_base_unconfigured")
parsed = stored[0]
path = parsed.path.rstrip("/")
request_path = path + "/models" if path.endswith("/v1") else path + "/v1/models"
base = urlunsplit((parsed.scheme, parsed.netloc, request_path, "", ""))
request = urllib.request.Request(
    base, headers={"Authorization": "Bearer " + key}
)
try:
    opener = urllib.request.build_opener(NoRedirect())
    with opener.open(request, timeout=20) as response:
        payload = json.load(response)
except urllib.error.HTTPError as error:
    print(json.dumps({"error_status": error.code}))
    raise SystemExit(0)
except Exception:
    fail("provider_unreachable")
items = payload.get("data") if isinstance(payload, dict) else None
if not isinstance(items, list):
    fail("model_list_invalid")
models = [item["id"] for item in items
          if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"]]
print(json.dumps({"models": models}))
'''


def _container_name() -> str:
    """Return the configured LiteLLM container name without probing secrets."""
    return os.environ.get("LITELLM_CONTAINER", "agent-gateway-litellm-1").strip() or "agent-gateway-litellm-1"


def discover_model_ids(
    credential_name: str,
    provider_base: str,
    *,
    container: str | None = None,
    runner=subprocess.run,
) -> list[str]:
    """Return model IDs authorized by one LiteLLM-stored credential.

    The runner executes the decrypt-and-request script inside LiteLLM. Only a
    JSON list of model IDs crosses the process boundary. Missing credentials,
    unusable redacted values, provider failures, and malformed replies raise a
    stable ``RuntimeError`` category without reflecting upstream response text.
    """
    if not credential_name.strip():
        raise ValueError("credential_name_unconfigured")
    _validate_provider_base(provider_base)
    try:
        completed = runner(
            [
                "docker", "exec", "-i",
                "-e", f"STORED_CREDENTIAL_NAME={credential_name}",
                "-e", f"STORED_CREDENTIAL_BASE={provider_base.rstrip('/')}",
                container or _container_name(), "python", "-",
            ],
            input=DISCOVERY_SCRIPT,
            text=True,
            capture_output=True,
            timeout=45,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("stored_credential_discovery_timeout") from error
    except OSError as error:
        raise RuntimeError("stored_credential_discovery_unavailable") from error
    if completed.returncode != 0:
        raise RuntimeError("stored_credential_discovery_failed")
    try:
        payload: Any = json.loads(completed.stdout)
    except (TypeError, ValueError) as error:
        raise RuntimeError("stored_credential_reply_invalid") from error
    if not isinstance(payload, dict):
        raise RuntimeError("stored_credential_reply_invalid")
    error_category = payload.get("error")
    if error_category is not None:
        if isinstance(error_category, str) and error_category in _ALLOWED_ERROR_CATEGORIES:
            raise RuntimeError(error_category)
        raise RuntimeError("stored_credential_reply_invalid")
    error_status = payload.get("error_status")
    if error_status is not None:
        if type(error_status) is int and error_status in _ALLOWED_HTTP_STATUSES:
            raise RuntimeError(f"provider_http_{error_status}")
        raise RuntimeError("stored_credential_reply_invalid")
    models = payload.get("models")
    if not isinstance(models, list) or any(not isinstance(item, str) for item in models):
        raise RuntimeError("stored_credential_reply_invalid")
    return list(dict.fromkeys(models))
