"""Build ablate.safetensors: per layer 8-33, the rank-2 output edit for the attention and MLP sublayers.

Directions come from the SC117 P3 rank-2 adapter (unit-normalised lora_b columns, which are orthogonal as stored).
Strengths are 2x2 matrices fitted against the packed weights on the cloud GPU (calib_C.json), so the edit applied
to a sublayer's output y is  y - Q C Q^T y  (stored as u = Q C, v = Q).

usage: build_addon.py ADAPTER.gguf calib_C.json OUT.safetensors [fit|sym|snap]
  fit  : use the fitted matrices as they are
  sym  : symmetrise them
  snap : symmetrise, keep the fitted axes, set the two strengths to the recipe's exact 1.50 and 1.75 (used build)
"""
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from safetensors.numpy import save_file

from gguf_lora import read_gguf, tensor


def main(adapter, calib_path, out, mode="fit"):
    _, T, data = read_gguf(adapter)
    calib = json.load(open(calib_path))
    tensors = {}
    for L in range(8, 34):
        writer = "attn_output" if f"blk.{L}.attn_output.weight.lora_b" in T else "ssm_out"
        for which, name in (("attn", writer), ("mlp", "ffn_down_shexp")):
            B = tensor(data, T[f"blk.{L}.{name}.weight.lora_b"]).astype(np.float64)
            Q = B / np.linalg.norm(B, axis=0, keepdims=True)
            entry = calib[str(L)][which]
            C = np.array(entry["C"] if isinstance(entry, dict) else entry, dtype=np.float64)
            if mode in ("sym", "snap"):
                C = (C + C.T) / 2
            if mode == "snap":
                _, vecs = np.linalg.eigh(C)
                C = vecs @ np.diag([1.5, 1.75]) @ vecs.T
            tensors[f"ablate.{L}.{which}.u"] = np.ascontiguousarray((Q @ C).astype(np.float32))
            tensors[f"ablate.{L}.{which}.v"] = np.ascontiguousarray(Q.astype(np.float32))
    save_file(tensors, out)
    stat = sum(float(np.abs(tensors[k]).sum()) for k in sorted(tensors))
    digest = hashlib.sha256()
    for key in sorted(tensors):
        digest.update(key.encode())
        digest.update(tensors[key].tobytes())
    print(f"{out}: {len(tensors)} tensors, abs-sum {stat:.4f}, content sha256 {digest.hexdigest()}")


if __name__ == "__main__":
    main(*sys.argv[1:])
