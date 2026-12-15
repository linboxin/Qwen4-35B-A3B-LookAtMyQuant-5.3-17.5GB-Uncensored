#!/bin/zsh
# Local server that speaks the OpenAI chat API, reachable from this machine only (127.0.0.1).
#   ./serve.sh            then point a client at http://127.0.0.1:8080/v1
#   ./serve.sh --ui       also serves a chat page at http://127.0.0.1:8080/
# PORT sets the port (default 8080). EFFORT sets thinking: none (default), low, medium, high.
# STRENGTH works as in chat.sh: 1.0 = full edit (default), 0 = the original model.
DIR="${0:A:h}"
export LAMQ_ABLATE="$DIR/addon/ablate.safetensors"
export LAMQ_ABLATE_SCALE="${STRENGTH:-1.0}"
exec "$DIR/venv/bin/lamq" serve "$DIR/model-5.3GB-split" --router-mode stock --no-mtp \
  --reasoning-effort "${EFFORT:-none}" --host 127.0.0.1 --port "${PORT:-8080}" "$@"
