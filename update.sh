#!/usr/bin/env bash
# Move llama.cpp to the latest upstream release, rebuild, drop containers on the old image,
# and restart the server if it was running.
set -euo pipefail
cd "$(dirname "$0")"

# --- configuration ---------------------------------------------------------
SUBMODULE="llama.cpp"
IMAGE="llama-cpp"
CONTAINER="llama_cpp"
# ---------------------------------------------------------------------------

C='\033[96m'; RS='\033[0m'
say() { echo -e "${C}==>${RS} $*"; }

[ -z "$(git -C "$SUBMODULE" status --porcelain)" ] || {
  echo "$SUBMODULE has local changes — refusing to update (patches belong in this repo, not upstream)" >&2
  exit 1
}

OLD=$(git -C "$SUBMODULE" describe --tags 2>/dev/null || echo unknown)
git -C "$SUBMODULE" fetch -q --tags origin
TAG=$(git -C "$SUBMODULE" tag -l 'b[0-9]*' --sort=-v:refname | head -1)

if [ "$OLD" = "$TAG" ] && docker image inspect "$IMAGE:$TAG" >/dev/null 2>&1; then
  say "already on $TAG, image built"; exit 0
fi

was_running=$(docker ps -q -f name="^${CONTAINER}$")

git -C "$SUBMODULE" checkout -q "$TAG"
say "llama.cpp: $OLD -> $TAG"

# old container keeps serving during the build; a failed build leaves it untouched
./build-async.sh start
./build-async.sh wait

NEW_ID=$(docker image inspect -f '{{.Id}}' "$IMAGE:latest")
docker ps -aq | xargs -r docker inspect -f '{{.Config.Image}} {{.Image}} {{.Name}}' |
  while read -r ref id name; do
    [[ "$ref" == "$IMAGE":* && "$id" != "$NEW_ID" ]] || continue
    say "removing ${name#/} (old $ref)"
    docker rm -f "${name#/}" >/dev/null
  done

if [ -n "$was_running" ]; then
  say "restarting $CONTAINER on $TAG"
  exec ./start.sh
fi
say "done — $CONTAINER was not running; ./start.sh when needed"
