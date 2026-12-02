#!/usr/bin/env bash
# Install LiteLLM Lens and connect it to the gateway (docs:
# https://docs.litellm.ai/docs/proxy/lens/deployment/litellm).
#
# Run it once per host. Re-running is safe: the connection secrets are reused
# from the gateway env file, and Lens data is kept in its volumes.
#
#   GATEWAY_HOME=~/.config/agent-gateway ./scripts/lens-bootstrap.sh
#
# The script only writes Lens' own directory and two files in GATEWAY_HOME:
# ``lens-gateway.env`` (the four connection variables, chmod 600) and
# ``docker-compose.lens.yml`` (an overlay). Point compose at the overlay:
#
#   docker compose -f docker-compose.yml -f docker-compose.lens.yml up -d --no-deps litellm
#
# or copy the overlay's two blocks into the existing compose file and re-create
# the gateway container with ``docker compose up -d --no-deps litellm``.
# ``docker compose restart`` does NOT apply: it reuses the container, so the
# new env file and the ``lens`` network never reach the process.
set -euo pipefail

LENS_HOME="${LENS_HOME:-$HOME/.config/lens}"
GATEWAY_HOME="${GATEWAY_HOME:-$HOME/.config/agent-gateway}"
LENS_PORT="${LENS_PORT:-4318}"
COMPOSE="${COMPOSE:-docker compose}"

command -v curl >/dev/null || { echo "curl is required" >&2; exit 1; }
[ -f "$GATEWAY_HOME/docker-compose.yml" ] || {
  echo "no docker-compose.yml in $GATEWAY_HOME" >&2; exit 1
}
$COMPOSE version | grep -qE 'v?2\.(2[4-9]|[3-9][0-9])|v?[3-9]\.' || {
  echo "Lens needs Docker Compose 2.24 or newer; see $COMPOSE version" >&2; exit 1
}

mkdir -p "$LENS_HOME" "$GATEWAY_HOME"
cd "$LENS_HOME"
# Download to a temporary file and move it into place only on success: a dropped
# connection otherwise leaves a truncated compose.yaml that every later run
# trusts because the file exists.
if [ ! -f compose.yaml ]; then
  tmp=$(mktemp "$LENS_HOME/compose.yaml.XXXXXX")
  trap 'rm -f "$tmp"' EXIT
  curl -fsSL -o "$tmp" https://raw.githubusercontent.com/BerriAI/lens/main/deploy/lens/compose.yaml
  mv -f "$tmp" compose.yaml
  trap - EXIT
fi

# The ClickHouse build Lens pins needs AVX2. On a host without it the server
# dies with "Illegal instruction" and Lens never becomes healthy, so pin the
# last release line that still runs on SSE4.2-only CPUs.
if ! grep -qw avx2 /proc/cpuinfo; then
  cat > docker-compose.override.yml <<'EOF'
# Host CPU has no AVX2: run a ClickHouse build that supports it.
services:
  clickhouse:
    image: clickhouse/clickhouse-server:25.8.33.6
EOF
fi

# ``up --wait`` only waits for the container to run: the compose file declares
# no healthcheck, so it says nothing about the HTTP server. Poll the readiness
# route with a bounded budget instead of trusting one curl.
wait_ready() {
  attempt=0
  until curl --fail --silent --max-time 2 \
      "http://127.0.0.1:$LENS_PORT/health/ready" >/dev/null 2>&1; do
    attempt=$((attempt + 1))
    if [ "$attempt" -ge 30 ]; then
      echo "Lens is not ready at http://127.0.0.1:$LENS_PORT/health/ready after 60s" >&2
      return 1
    fi
    sleep 2
  done
}
$COMPOSE up -d --wait
wait_ready

# Reuse the connection secrets if the gateway already has them; generate a pair
# only on first install. Both services must carry the same two values, so the
# Lens .env is synchronised even when the gateway file already had them.
gateway_env="$GATEWAY_HOME/lens-gateway.env"
lens_env="$LENS_HOME/.env"
if [ -f "$gateway_env" ]; then
  service_token=$(sed -n 's/^LITELLM_LENS_SERVICE_TOKEN=//p' "$gateway_env")
  gateway_secret=$(sed -n 's/^LENS_GATEWAY_SECRET=//p' "$gateway_env")
fi
if [ -z "${service_token:-}" ] || [ -z "${gateway_secret:-}" ]; then
  service_token=$(openssl rand -hex 32)
  gateway_secret=$(openssl rand -hex 32)
fi

set_env() {
  key=$1 value=$2 file=$3
  if grep -q "^$key=" "$file"; then
    sed -i "s|^$key=.*|$key=$value|" "$file"
  else
    printf '%s=%s\n' "$key" "$value" >> "$file"
  fi
}

# The Lens container reads both from its .env (env_file in compose.yaml).
touch "$lens_env"
chmod 600 "$lens_env"
lens_before=$(cat "$lens_env")
set_env LITELLM_LENS_SERVICE_TOKEN "$service_token" "$lens_env"
set_env LENS_GATEWAY_SECRET "$gateway_secret" "$lens_env"
grep -q '^LENS_GATEWAY_PUBLIC_URL=' "$lens_env" \
  || printf '%s\n' 'LENS_GATEWAY_PUBLIC_URL=http://localhost:4000' >> "$lens_env"
if [ "$lens_before" != "$(cat "$lens_env")" ]; then
  # New secrets change the environment, so the container is re-created -- and
  # the successful readiness check above no longer applies to the new process.
  $COMPOSE up -d lens
  wait_ready
fi

umask 077
cat > "$gateway_env" <<EOF
LITELLM_LENS_URL=http://lens:4318
LITELLM_LENS_PUBLIC_URL=http://127.0.0.1:$LENS_PORT
LITELLM_LENS_SERVICE_TOKEN=$service_token
LENS_GATEWAY_SECRET=$gateway_secret
EOF
# umask does not change a file that already existed; the secrets are the point.
chmod 600 "$gateway_env"

cat > "$GATEWAY_HOME/docker-compose.lens.yml" <<'EOF'
# Overlay that connects the gateway to Lens. Merge it with -f, or copy these
# blocks into the main compose file. Keep the service's other networks.
services:
  litellm:
    env_file:
      - ./lens-gateway.env
    networks: [default, lens]
networks:
  lens:
    external: true
    name: lens_default
EOF

cat <<EOF
Lens is running at http://127.0.0.1:$LENS_PORT/ui/
Admin token: $LENS_HOME/.env (LENS_ADMIN_TOKEN)

Next:
  cd $GATEWAY_HOME
  $COMPOSE -f docker-compose.yml -f docker-compose.lens.yml up -d --no-deps litellm
  curl -H "Authorization: Bearer \$LITELLM_MASTER_KEY" http://127.0.0.1:4000/lens/service

Expose the gateway for browser sign-in only on a trusted host: add
LENS_GATEWAY_PUBLIC_URL=http://localhost:4000 to the Lens service.
EOF
