#!/bin/zsh
# Start the AWS machine, open a private tunnel to it and open the chat page.
#   ./aws-start.sh
# Keep this window open while you use the model; Ctrl-C closes the tunnel.
# The machine stops itself after 30 minutes without requests. ./aws-stop.sh stops it at once.
# The model is then at http://127.0.0.1:8080/ (chat page) and http://127.0.0.1:8080/v1 (OpenAI-style API),
# reachable from this laptop only. NO_OPEN=1 skips opening the browser.
DIR="${0:A:h}"
source "$DIR/aws-host.env" || { echo "Missing aws-host.env (see aws-host.env.example)"; exit 1; }
export PATH="$DIR/tools/sessionmanager-bundle/bin:$PATH"
command -v session-manager-plugin >/dev/null || { echo "AWS's Session Manager plugin is missing (expected in tools/)"; exit 1; }
PORT="${PORT:-8080}"
URL="http://127.0.0.1:$PORT"
state() { aws ec2 describe-instances --region "$REGION" --instance-ids "$INSTANCE_ID" --query 'Reservations[0].Instances[0].State.Name' --output text; }
tunnel_up() { [ -n "${TUNNEL:-}" ] && kill -0 "$TUNNEL" 2>/dev/null; }
open_tunnel() {
  aws ssm start-session --region "$REGION" --target "$INSTANCE_ID" \
    --document-name AWS-StartPortForwardingSession \
    --parameters "portNumber=8080,localPortNumber=$PORT" >> "$DIR/.tunnel.log" 2>&1 &
  TUNNEL=$!
}
close_tunnel() { [ -n "${TUNNEL:-}" ] && { pkill -P "$TUNNEL" 2>/dev/null; kill "$TUNNEL" 2>/dev/null; }; TUNNEL=""; }
trap 'close_tunnel; exit' INT TERM
trap 'close_tunnel' EXIT

if curl -sf -o /dev/null --max-time 3 "$URL/v1/models"; then
  echo "Port $PORT already answers; a tunnel seems to be open in another window."; exit 0
fi
T0=$(date +%s)
s=$(state) || exit 1
if [ "$s" = stopping ]; then
  echo "The machine is still stopping; waiting for that to finish..."
  aws ec2 wait instance-stopped --region "$REGION" --instance-ids "$INSTANCE_ID"; s=stopped
fi
if [ "$s" = stopped ]; then
  echo "Starting the machine..."
  aws ec2 start-instances --region "$REGION" --instance-ids "$INSTANCE_ID" > /dev/null || exit 1
elif [ "$s" != running ] && [ "$s" != pending ]; then
  echo "The machine is in state '$s'; cannot start it."; exit 1
fi
aws ec2 wait instance-running --region "$REGION" --instance-ids "$INSTANCE_ID" || exit 1
echo "Waiting for the machine to accept connections..."
until [ "$(aws ssm describe-instance-information --region "$REGION" --filters "Key=InstanceIds,Values=$INSTANCE_ID" --query 'InstanceInformationList[0].PingStatus' --output text 2>/dev/null)" = Online ]; do sleep 3; done
echo "Opening the tunnel and waiting for the model to load..."
: > "$DIR/.tunnel.log"
n=0
until curl -sf -o /dev/null --max-time 5 "$URL/v1/models"; do
  tunnel_up || open_tunnel
  n=$((n+1))
  if [ $n -gt 240 ]; then echo "The model did not answer within 12 minutes. See .tunnel.log"; exit 1; fi
  sleep 3
done
echo "Ready after $(( $(date +%s) - T0 )) seconds: $URL/   (API: $URL/v1)"
[ "${NO_OPEN:-0}" = 1 ] || open "$URL/"
echo "Leave this window open. Ctrl-C closes the tunnel; the machine stops itself after 30 idle minutes."
n=0
while true; do
  sleep 5
  n=$((n+1))
  # every 30 seconds, and whenever the tunnel drops, see whether the machine is still on
  if ! tunnel_up || [ $((n % 6)) -eq 0 ]; then
    if [ "$(state)" != running ]; then echo "The machine has stopped."; exit 0; fi
    tunnel_up || open_tunnel
  fi
done
