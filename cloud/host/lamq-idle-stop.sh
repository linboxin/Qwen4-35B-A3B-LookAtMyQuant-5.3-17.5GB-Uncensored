#!/bin/bash
# Stop this machine when the model server has done no work for IDLE_MINUTES (default 30).
# Runs every minute from /etc/cron.d/lamq-idle-stop. "Work" is measured by the server process's CPU time:
# an idle server uses about 0.02 s of CPU a minute, a single short answer about 2 s. Health checks and an
# open chat page do not count. The minutes are read from /etc/lamq-idle-minutes.
IDLE_MINUTES=$(cat /etc/lamq-idle-minutes 2>/dev/null || echo 30)
STATE=/run/lamq-idle; mkdir -p "$STATE"
now=$(date +%s)
boot=$(date -d "$(uptime -s)" +%s)
if [ ! -f /opt/lamq/BOOTSTRAP_DONE ]; then
  # first-time setup still running: only stop if it has clearly hung
  [ $(( now - boot )) -ge 5400 ] && /sbin/shutdown -h now
  exit 0
fi
active=0
pid=$(systemctl show lamq-serve.service -p MainPID --value 2>/dev/null)
if [ -n "$pid" ] && [ "$pid" != 0 ] && [ -r "/proc/$pid/stat" ]; then
  ticks=$(awk '{print $14+$15}' "/proc/$pid/stat")
  prev=$(cat "$STATE/ticks" 2>/dev/null || echo 0)
  prevpid=$(cat "$STATE/pid" 2>/dev/null || echo 0)
  echo "$ticks" > "$STATE/ticks"; echo "$pid" > "$STATE/pid"
  # a new server process, or more than 0.3 s of CPU (30 ticks) since the last check, counts as activity
  if [ "$pid" != "$prevpid" ] || [ $(( ticks - prev )) -gt 30 ]; then active=1; fi
fi
util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1)
if [ "${util:-0}" -gt 10 ] 2>/dev/null; then active=1; fi
[ "$active" = 1 ] && touch /run/lamq-keepalive
last=$boot
if [ -e /run/lamq-keepalive ]; then t=$(stat -c %Y /run/lamq-keepalive); [ "$t" -gt "$last" ] && last=$t; fi
echo "$(date -u +%T) active=$active idle_for=$(( now - last ))s limit=$(( IDLE_MINUTES * 60 ))s" > "$STATE/last-check"
if [ $(( now - last )) -ge $(( IDLE_MINUTES * 60 )) ]; then
  logger "lamq-idle-stop: no work for ${IDLE_MINUTES} minutes, stopping the machine"
  /sbin/shutdown -h now
fi
