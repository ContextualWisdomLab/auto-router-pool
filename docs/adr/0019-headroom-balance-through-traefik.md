# ADR 0019 — Balance Headroom across local and remote hosts through Traefik

- Status: accepted
- Date: 2026-12-20

## Context

Headroom is the `headroom-ai[proxy]==0.43.1` compression proxy. In this
deployment LiteLLM reaches it through the `headroom-compression` pre-call
guardrail (`api_base: http://headroom:8787`, `default_on: true`,
`unreachable_fallback: fail_open`, `ccr_retrieval: true`). The name `headroom`
resolves through `extra_hosts` to the host gateway on port 8787, which is
the Traefik `headroom` entrypoint. The Traefik file provider's `headroom` service
lists the three local replicas (`127.0.0.1:8687-8689`) and a remote replica
(listed only in the Traefik dynamic file). The remote replica was already running with the same image
(`agent-gateway-headroom:0.43.1`, image ID `275258a43a34`), the same `HEADROOM_*`
environment and its own state volume, but the code, tests and docs did not
describe it, and the file had no retry or rollback record.

The guardrail only calls `POST /v1/compress` and `GET /v1/retrieve/{hash}`.
`/v1/compress` is a pure function of its request body. CCR entries live in each
instance's own `ccr_store.db`, and `/v1/retrieve` is loopback-only in 0.43.1
with no `HEADROOM_PROXY_TOKEN` configured. Retrieval therefore does not reach any
instance through Traefik, local or remote, and this is a limitation of the
current deployment, not of the balancer.

## Decision

- Keep Traefik as the balancer. It already health-checks the `headroom` service
  on `/health` every 10 s and ejects a failing backend. Adding the remote server
  to that service is the whole data-plane change.
- Treat the Traefik dynamic file as the inventory. The host list is not in code.
  `auto_router_pool.headroom` reads the server list, probes each listed instance
  and the entrypoint, and reports the per-backend split from the Traefik access
  log. It can rewrite only the `url` lines of one service, keep a timestamped
  backup beside the file, and read the result back.
- Refuse to add a server that does not answer `/health` with
  `status: healthy, ready: true`. Removing a server is never blocked by its
  health.
- Add a `retry` middleware (2 attempts, 100 ms initial interval) to the `headroom`
  router. It covers the window between an instance dying and the next health
  check ejecting it. It is safe because `/v1/compress` is idempotent for the same
  body.
- Rollback is the same command with the loopback subset (`rollback_servers` in the
  check report), or a restore of the backup file.

## Consequences

Positive: one balancer and one health policy for every Headroom instance; a
listed but idle instance is reported; rollback is one command and is verified by
readback. The remote replica is no longer a hidden entry in a file.

Negative: `/v1/retrieve` still answers only on loopback inside each container, so
CCR retrieval through the guardrail is not served by any instance. Compression is
stateful per instance (`compression_cache.db`, `savings_events.jsonl`), so the
savings counters are per host. A future fix needs a proxy token or a shared CCR
store and is out of scope here. The remote host's container was created before
this change and is not described by any compose file in this repository; its
creation command is not recorded here.

Limits of the apply path: it locks the dynamic file itself (a
`.headroom.lock` file beside it), does not follow redirects when judging health,
and keeps the file's line endings. Its readback proves the file, not that Traefik
reloaded it; the report says `traefik_adoption: unverified`. Confirm a removal
from the access log with `--headroom-check --headroom-access-log`.

## Alternatives considered

- LiteLLM router deployments for Headroom: rejected. The guardrail is a single
  `api_base`, not a model group, so a router would not reach it.
- A second Traefik or nginx in front: rejected. Traefik already runs and owns the
  health policy.
- Hard-coding the remote host address in code or in the compose file: rejected. The host
  belongs in the inventory the project already reads.
- Retry on every status code: rejected. Only transport failures are retried by
  Traefik's default policy, which avoids duplicating an upstream call.
