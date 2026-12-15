#!/bin/zsh
# One-shot question to the uncensored low-memory build. See chat.sh for STRENGTH.
# Examples:  ./ask.sh "What is 17 times 23?"        MAX_TOKENS=800 ./ask.sh "..." --thinking
DIR="${0:A:h}"
export LAMQ_ABLATE="$DIR/addon/ablate.safetensors"
export LAMQ_ABLATE_SCALE="${STRENGTH:-1.0}"
exec "$DIR/venv/bin/lamq" generate "$DIR/model-5.3GB-split" --router-mode stock -p "$1" --max-tokens "${MAX_TOKENS:-512}" --stats "${@:2}"
