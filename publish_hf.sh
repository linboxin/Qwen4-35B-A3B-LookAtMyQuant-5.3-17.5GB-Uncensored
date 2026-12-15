#!/bin/zsh
# Publish this repository's files as a Hugging Face model repo, with a model-card header on the README.
#   ./publish_hf.sh USER/Qwen4-35B-A3B-LookAtMyQuant-5.3-17.5GB-Uncensored            private (the default)
#   ./publish_hf.sh USER/Qwen4-35B-A3B-LookAtMyQuant-5.3-17.5GB-Uncensored --public   public
# Needs a Hugging Face login on this machine first:  venv/bin/hf auth login
# Uploads the files of the last git commit, so commit before publishing.
set -e
DIR="${0:A:h}"
REPO="${1:-}"
[ -n "$REPO" ] || { echo "usage: $0 USER/NAME [--public]"; exit 1; }
VIS=(--private); [ "${2:-}" = "--public" ] && VIS=()
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
git -C "$DIR" archive HEAD | tar -x -C "$STAGE"
{ cat "$DIR/hf-card-header.yml"; echo; cat "$DIR/README.md"; } > "$STAGE/README.md"
rm -f "$STAGE/hf-card-header.yml" "$STAGE/publish_hf.sh" "$STAGE/.gitignore"
"$DIR/venv/bin/hf" upload "$REPO" "$STAGE" . --repo-type model "${VIS[@]}" \
  --commit-message "Publish from git commit $(git -C "$DIR" rev-parse --short HEAD)"
