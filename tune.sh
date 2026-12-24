#!/usr/bin/env bash
# Sweep llama-server flags and benchmark each. Restarts the container per variant,
# so do not run this while agents depend on :8000. Fold the winner into model.conf.
set -euo pipefail
cd "$(dirname "$0")"
source ./model.conf

# --- configuration ---------------------------------------------------------
IMAGE="${ENGINE%.cpp}-cpp:latest"
MEM_LIMIT=64g       # OOM kills the container, not the host/agent (pinned host memory is unreclaimable)
CONTAINER="llama_tune"
SERVE_CONTAINER="llama_cpp"
MODELS_DIR="/home/joran/models/gguf"
PORT=8000
THREADS=12
LOAD_MODE=none      # same as start.sh
RESULTS="tune.results"

# name|extra llama-server args|extra env; both appended after model.conf's (last wins). NOSPEC in args drops --spec-*
VARIANTS=(
  "mtp_base          ||"
  "mtp_fp4tc         ||CHONK_SM120A_MXFP4_TC=1"
  "nospec_base       |NOSPEC|"
  "nospec_lm         |NOSPEC --batch-size 16384|CHONK_PP_LAYER_MAJOR=1"
  "nospec_lm_fp4tc   |NOSPEC --batch-size 16384|CHONK_PP_LAYER_MAJOR=1 CHONK_SM120A_MXFP4_TC=1"
  "mtp_base          ||"
  "mtp_fp4tc         ||CHONK_SM120A_MXFP4_TC=1"
)
# ---------------------------------------------------------------------------

C='\033[96m'; G='\033[92m'; R='\033[91m'; RS='\033[0m'
say() { echo -e "${C}==>${RS} $*"; }

cleanup() { docker rm -f "$CONTAINER" >/dev/null 2>&1 || true; }
vllm=$(docker ps -q --filter "name=vllm_")
serve=$(docker ps -q --filter "name=^${SERVE_CONTAINER}$")
trap 'cleanup; [ -z "$vllm$serve" ] || docker start $vllm $serve >/dev/null' EXIT

[ -z "$vllm" ] || docker stop $vllm >/dev/null
[ -z "$serve" ] || docker stop $serve >/dev/null

: >"$RESULTS"
for v in "${VARIANTS[@]}"; do
  IFS='|' read -r name args env <<<"$v"; name="${name// /}"
  say "variant ${name}: ${args} ${env}"
  base=("${SERVER_ARGS[@]}")
  if [[ $args == *NOSPEC* ]]; then
    args="${args//NOSPEC/}"; base=()
    for ((i = 0; i < ${#SERVER_ARGS[@]}; i++)); do
      [[ ${SERVER_ARGS[i]} == --spec-* ]] && { i=$((i + 1)); continue; }
      base+=("${SERVER_ARGS[i]}")
    done
  fi
  cleanup
  sleep 3

  # shellcheck disable=SC2086
  docker run -d --name "$CONTAINER" \
    --runtime nvidia --gpus all --restart no \
    -v "${MODELS_DIR}/${NAME}:/model:ro" -v "$PWD/templates:/templates:ro" -p "${PORT}:${PORT}" --ipc=host \
    --memory "$MEM_LIMIT" "${SERVER_ENV[@]/#/--env=}" ${env:+$(printf -- '--env=%s ' $env)} \
    --health-cmd "curl -f http://localhost:${PORT}/health || exit 1" \
    --health-interval 30s --health-start-interval 5s --health-timeout 5s \
    --health-retries 120 --health-start-period 30s \
    "$IMAGE" \
    --model "/model/${MODEL_FILE}" --alias "$ALIAS" \
    --n-gpu-layers 999 --threads "$THREADS" --ctx-size "$CONTEXT_SIZE" --load-mode "$LOAD_MODE" \
    --parallel 1 --jinja --flash-attn on \
    --host 0.0.0.0 --port "$PORT" "${base[@]}" $args >/dev/null

  ok=0
  for _ in $(seq 180); do
    s=$(docker inspect --format='{{.State.Health.Status}}' "$CONTAINER" 2>/dev/null || echo gone)
    [ "$s" = healthy ] && { ok=1; break; }
    docker ps -q -f name="^${CONTAINER}$" | grep -q . || break
    sleep 2
  done
  if [ "$ok" != 1 ]; then
    echo -e "${R}${name}: failed to start${RS}"
    { echo "### $name ($args $env)"; echo "FAILED TO START"; docker logs --tail 15 "$CONTAINER" 2>&1; } >>"$RESULTS"
    continue
  fi

  vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  { echo "### $name ($args $env)  vram=${vram}MiB"
    ./bench.sh 2>&1 | grep -E "n=|avg sm" || true
    echo -n "  echo-test: "; ./bench-spec.sh 2>&1 | head -1 || true
    echo -n "  needle: "; ./needle-test.sh 2>&1 | tr '\n' ' ' || true; echo
    docker stop -t 30 "$CONTAINER" >/dev/null; docker logs "$CONTAINER" 2>&1 | grep -E "moe-cache-mib  |superbatch|slots|hit rate" | sort -u -k5 | head -8 || true; } >>"$RESULTS"
  tail -n 16 "$RESULTS"
done

say "results in ${RESULTS}"
cat "$RESULTS"
