#!/bin/zsh
# Interactive chat with the uncensored low-memory build of Qwen4-35B-A3B (LookAtMyQuant 5.3 GB split).
# STRENGTH sets how strongly the refusal edit is applied:
#   1.0 = default, full strength (about 3-4 refusals per 100 test prompts)
#   0.7 = milder (roughly 19 per 100)
#   0   = the original, unedited model (94 per 100)
# Examples:  ./chat.sh        ./chat.sh --thinking        STRENGTH=0 ./chat.sh
DIR="${0:A:h}"
export LAMQ_ABLATE="$DIR/addon/ablate.safetensors"
export LAMQ_ABLATE_SCALE="${STRENGTH:-1.0}"
exec "$DIR/venv/bin/lamq" chat "$DIR/model-5.3GB-split" --router-mode stock --stats "$@"
