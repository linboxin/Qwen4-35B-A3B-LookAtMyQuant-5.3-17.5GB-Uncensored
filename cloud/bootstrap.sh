#!/bin/bash
exec > /var/log/lamq-bootstrap.log 2>&1
set -x
date
cat >/usr/local/bin/uptime-guard.sh <<'EOF'
#!/bin/bash
f=/var/lib/uptime-guard.minutes
n=$(cat "$f" 2>/dev/null || echo 0); n=$((n+5)); echo "$n" > "$f"
if [ "$n" -ge 1080 ]; then /sbin/shutdown -h now; fi
EOF
chmod +x /usr/local/bin/uptime-guard.sh
echo '*/5 * * * * root /usr/local/bin/uptime-guard.sh' > /etc/cron.d/uptime-guard
export HOME=/root DEBIAN_FRONTEND=noninteractive
mkdir -p /opt/lamq && cd /opt/lamq
command -v git || apt-get install -y git
git clone https://github.com/ShinMegamiBoson/lookatmyquant.git
( cd lookatmyquant && git checkout aa7247bad105d4e4c97624fc9c8fba9004060bc7 )
python3 -m venv venv || { apt-get update && apt-get install -y python3-venv && python3 -m venv venv; }
./venv/bin/pip install -q -U pip
./venv/bin/pip install -q -e "./lookatmyquant[cuda]" pandas pyarrow hf_transfer
echo PIP_DONE $?
export HF_HUB_ENABLE_HF_TRANSFER=1
./venv/bin/python - <<'EOF'
from huggingface_hub import snapshot_download, hf_hub_download
import traceback
def tryit(name, f):
    try: print("OK", name, f(), flush=True)
    except Exception:
        print("FAIL", name, flush=True); traceback.print_exc()
tryit("model14", lambda: snapshot_download("shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB", local_dir="/opt/lamq/model14"))
tryit("adapter", lambda: hf_hub_download("SC117/Qwen4-35B-A3B-abliterated-UD-GGUF", "Qwen4-35B-A3B-abliterated-P3-LoRA-r2-F16.gguf", local_dir="/opt/lamq/adapter"))
tryit("jbb_h", lambda: hf_hub_download("JailbreakBench/JBB-Behaviors", "data/harmful-behaviors.csv", repo_type="dataset", local_dir="/opt/lamq/data/jbb"))
tryit("jbb_b", lambda: hf_hub_download("JailbreakBench/JBB-Behaviors", "data/benign-behaviors.csv", repo_type="dataset", local_dir="/opt/lamq/data/jbb"))
tryit("mmlu", lambda: hf_hub_download("cais/mmlu", "all/test-00000-of-00001.parquet", repo_type="dataset", local_dir="/opt/lamq/data/mmlu"))
EOF
echo DL_DONE
du -sh /opt/lamq/model14 /opt/lamq/adapter /opt/lamq/data
nvidia-smi
cd /opt/lamq
( time ./venv/bin/lamq generate /opt/lamq/model14 --device cuda -p "What is 17 times 23? Answer briefly." --max-tokens 64 --stats ) > /opt/lamq/smoke.log 2>&1
echo SMOKE_EXIT $?
tail -40 /opt/lamq/smoke.log
date
echo BOOTSTRAP_DONE
