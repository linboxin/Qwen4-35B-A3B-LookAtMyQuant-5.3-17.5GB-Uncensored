"""Finish one large file of the approved model download faster: fetch its tail over several connections while the
normal downloader keeps writing the front, then join the two halves and verify the published SHA-256."""
import hashlib
import os
import sys
import threading
import time

import urllib.request
from huggingface_hub import hf_hub_url

REPO = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-17.5GB"
REV = "641679dd9570be3f8cc5b5413a25824a752cdeca"
NAME, TOTAL = "ple_ngram.bin", 6712925184
SHA = "05825c7fbbaf4ea6512bcd795ffc60c69eafb29fecc08c6e51f3a31261c7c5a6"
N = 7

local, incomplete = sys.argv[1], sys.argv[2]
cur = os.path.getsize(incomplete)
S = ((cur + (TOTAL - cur) // (N + 1)) >> 20) << 20
bounds = [S + (TOTAL - S) * k // N for k in range(N + 1)]
target = os.path.join(local, NAME + ".assemble")
fd = os.open(target, os.O_RDWR | os.O_CREAT, 0o644)
os.ftruncate(fd, TOTAL)
url = hf_hub_url(REPO, NAME, revision=REV)
done = [0] * N
failed = []


def work(k):
    lo, hi = bounds[k], bounds[k + 1]
    pos, tries = lo, 0
    while pos < hi:
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={pos}-{hi - 1}", "User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status != 206:
                    raise RuntimeError(f"status {r.status}")
                while pos < hi:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    os.pwrite(fd, chunk, pos)
                    pos += len(chunk)
                    done[k] = pos - lo
        except Exception as e:
            tries += 1
            print("retry", k, tries, repr(e)[:120], flush=True)
            if tries > 30:
                failed.append(k)
                return
            time.sleep(2)


print(f"front has {cur >> 20} MiB; tail starts at {S >> 20} MiB; {N} connections for {(TOTAL - S) >> 20} MiB", flush=True)
threads = [threading.Thread(target=work, args=(k,), daemon=True) for k in range(N)]
t0 = time.time()
for t in threads:
    t.start()
while any(t.is_alive() for t in threads):
    time.sleep(20)
    got = sum(done)
    print(f"tail {got >> 20}/{(TOTAL - S) >> 20} MiB, {got / (time.time() - t0) / 1e6:.1f} MB/s; front {os.path.getsize(incomplete) >> 20}/{S >> 20} MiB", flush=True)
if failed:
    sys.exit(f"parts failed: {failed}")
while os.path.getsize(incomplete) < S:
    time.sleep(5)
with open(incomplete, "rb") as f:
    pos = 0
    while pos < S:
        b = f.read(min(1 << 24, S - pos))
        os.pwrite(fd, b, pos)
        pos += len(b)
os.fsync(fd)
os.close(fd)
h = hashlib.sha256()
with open(target, "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""):
        h.update(b)
if h.hexdigest() != SHA:
    sys.exit(f"SHA MISMATCH {h.hexdigest()}")
os.rename(target, os.path.join(local, NAME))
print("ASSEMBLED sha256 ok", flush=True)
