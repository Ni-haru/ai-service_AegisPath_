#!/usr/bin/env bash
#
# run.sh — brings up the AI service with plain Docker, no compose.
#
# Usage:
#   ./run.sh              # mock mode: service only, no Ollama, instant
#   ./run.sh --with-ollama   # real mode: starts Ollama, pulls the model
#   ./run.sh --stop          # tear everything down
#
# What compose does for you and this script does manually:
#   1. creates a user-defined network so containers resolve each other
#      by NAME (ai-service can reach http://ollama:11434)
#   2. creates a named volume so pulled models survive a container rm
#   3. starts things in dependency order
#
# -e  exit on any failed command
# -u  error on undefined variables (catches typos in var names)
# -o pipefail  a failure anywhere in a pipe fails the whole pipe
set -euo pipefail

NETWORK="aegispath-net"
VOLUME="ollama-models"
AI_IMAGE="aegispath/ai-service:latest"
AI_NAME="ai-service"
OLLAMA_NAME="ollama"
MODEL="${OLLAMA_MODEL:-llama3.2}"
PORT="${PORT:-8001}"

log() { printf '\n\033[1;34m==>\033[0m %s\n' "$*"; }

stop_all() {
  log "Stopping containers"
  docker rm -f "$AI_NAME" "$OLLAMA_NAME" 2>/dev/null || true
  log "Done. Network and model volume kept — 'docker network rm $NETWORK' and 'docker volume rm $VOLUME' to remove them too."
  exit 0
}

[[ "${1:-}" == "--stop" ]] && stop_all

# Idempotent: creating a network/volume that already exists is an error,
# so check first. This lets you re-run the script safely.
docker network inspect "$NETWORK" >/dev/null 2>&1 || {
  log "Creating network $NETWORK"
  docker network create "$NETWORK"
}

log "Building $AI_IMAGE"
docker build -t "$AI_IMAGE" .

# Remove any previous instance so the script is re-runnable.
docker rm -f "$AI_NAME" >/dev/null 2>&1 || true

if [[ "${1:-}" == "--with-ollama" ]]; then
  docker volume inspect "$VOLUME" >/dev/null 2>&1 || docker volume create "$VOLUME"

  if ! docker ps --format '{{.Names}}' | grep -qx "$OLLAMA_NAME"; then
    log "Starting Ollama"
    docker rm -f "$OLLAMA_NAME" >/dev/null 2>&1 || true
    docker run -d --name "$OLLAMA_NAME" \
      --network "$NETWORK" \
      -v "$VOLUME":/root/.ollama \
      -p 11434:11434 \
      ollama/ollama
  fi

  log "Waiting for Ollama to accept connections"
  for i in {1..30}; do
    docker exec "$OLLAMA_NAME" ollama list >/dev/null 2>&1 && break
    sleep 2
    [[ $i -eq 30 ]] && { echo "Ollama did not start in 60s"; exit 1; }
  done

  # The model lives in the volume, not the image. Pulling is a one-time
  # cost; on re-runs Ollama sees it's already there and returns fast.
  # Skipping this is what produces the 404 'model not found'.
  log "Pulling model $MODEL (first run downloads ~2GB, later runs are instant)"
  docker exec "$OLLAMA_NAME" ollama pull "$MODEL"

  MODE_ENV=(-e MOCK_MODE=false -e "OLLAMA_HOST=http://${OLLAMA_NAME}:11434" -e "OLLAMA_MODEL=${MODEL}")
else
  log "Mock mode — no Ollama needed. Use --with-ollama for the real model."
  MODE_ENV=(-e MOCK_MODE=true)
fi

log "Starting $AI_NAME on port $PORT"
docker run -d --name "$AI_NAME" \
  --network "$NETWORK" \
  -p "${PORT}:8000" \
  "${MODE_ENV[@]}" \
  -e CORS_ORIGINS=http://localhost:3000 \
  --restart unless-stopped \
  "$AI_IMAGE"

log "Waiting for the service to report healthy"
for i in {1..20}; do
  status=$(docker inspect -f '{{.State.Health.Status}}' "$AI_NAME" 2>/dev/null || echo starting)
  [[ "$status" == "healthy" ]] && break
  sleep 2
done

echo
echo "  Service   http://localhost:${PORT}"
echo "  Docs      http://localhost:${PORT}/docs"
echo "  Liveness  http://localhost:${PORT}/health"
echo "  Readiness http://localhost:${PORT}/health/ready"
echo "  Logs      docker logs -f ${AI_NAME}"
echo "  Stop      ./run.sh --stop"
echo

# Readiness tells you whether the model is actually usable — this is the
# check that catches 'model not pulled' before your frontend hits it.
curl -s "http://localhost:${PORT}/health/ready" || true
echo