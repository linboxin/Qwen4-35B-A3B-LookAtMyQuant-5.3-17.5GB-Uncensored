#!/bin/bash
# First-boot setup of the AWS host (run as root; it was passed as the machine's user data).
# Machine: g6.xlarge (NVIDIA L4, 24 GB), 100 GB gp3 disk, AMI "Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.12
# (Ubuntu 24.04)", an instance profile that allows Systems Manager, no inbound network rules.
# After this script: copy addon/ablate.safetensors to /opt/lamq/addon/ and work/ablate.patch to /opt/lamq/incoming/
# (they were sent through a Systems Manager tunnel), then run the "finish" steps at the bottom.
exec > /var/log/lamq-bootstrap.log 2>&1
set -x
install -m 755 lamq-idle-stop.sh /usr/local/bin/lamq-idle-stop.sh 2>/dev/null   # or write it in place, as the user data did
echo 30 > /etc/lamq-idle-minutes
echo '* * * * * root /usr/local/bin/lamq-idle-stop.sh' > /etc/cron.d/lamq-idle-stop
export HOME=/root DEBIAN_FRONTEND=noninteractive
mkdir -p /opt/lamq/addon /opt/lamq/work /opt/lamq/incoming && cd /opt/lamq
command -v git || apt-get install -y git
git clone https://github.com/ShinMegamiBoson/lookatmyquant.git
( cd lookatmyquant && git checkout aa7247bad105d4e4c97624fc9c8fba9004060bc7 )
python3 -m venv venv || { apt-get update && apt-get install -y python3-venv && python3 -m venv venv; }
./venv/bin/pip install -q -U pip
./venv/bin/pip install -q -e "./lookatmyquant[cuda]" hf_transfer ninja
export HF_HUB_ENABLE_HF_TRANSFER=1
./venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
print("OK", snapshot_download("shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB", local_dir="/opt/lamq/model14"), flush=True)
PY
touch /opt/lamq/BOOTSTRAP_DONE

# --- finish (after the add-on and the patch have been copied over) ---
# git -C /opt/lamq/lookatmyquant apply /opt/lamq/incoming/ablate.patch
# sha256sum /opt/lamq/lookatmyquant/runtime_cuda/qwen4/model.py   # expect e663437c9598bcd0...f11388255
# The runtime's shipped table for the L4 picks a prefill kernel tile of [128, 64], which needs 120 KB of GPU shared
# memory against the card's 99 KB limit and crashes on the first request. Use [64, 64] (what the RTX 4090 table has):
# python3 -c "import json; p='/opt/lamq/lookatmyquant/runtime_cuda/inkling/tuning/nvidia-l4_sm89_58sm.json'; e=json.load(open(p)); e['params']['prefill']=[64,64]; json.dump(e, open('/opt/lamq/work/l4_tuning.json','w'), indent=1)"
# install -m 644 lamq-serve.service /etc/systemd/system/ && systemctl daemon-reload && systemctl enable --now lamq-serve.service
