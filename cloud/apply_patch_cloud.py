from pathlib import Path
p = Path("/opt/lamq/lookatmyquant/runtime_cuda/qwen4/model.py"); s = p.read_text()
assert "LAMQ_ABLATE" not in s
s = s.replace("import json\nimport math\nimport sys\n", "import json\nimport math\nimport os\nimport sys\n", 1)
helper_cuda = """_ABLATION_FILE: tuple[str, dict[str, torch.Tensor]] | None = None


def _ablation_factors(layer_idx: int, which: str, device: torch.device):
    \"\"\"Optional rank-r edit of one sublayer's output, y - (y @ v) @ u.T, read from the safetensors file named by
    LAMQ_ABLATE (keys ablate.{layer}.{attn|mlp}.u and .v, each [hidden, r]). LAMQ_ABLATE_SCALE scales its strength.\"\"\"
    global _ABLATION_FILE
    path = os.environ.get("LAMQ_ABLATE")
    if not path:
        return None
    if _ABLATION_FILE is None or _ABLATION_FILE[0] != path:
        _ABLATION_FILE = (path, st_load_pt(path))
    u = _ABLATION_FILE[1].get(f"ablate.{layer_idx}.{which}.u")
    v = _ABLATION_FILE[1].get(f"ablate.{layer_idx}.{which}.v")
    if u is None or v is None:
        return None
    scale = float(os.environ.get("LAMQ_ABLATE_SCALE", "1"))
    return ((scale * u.float()).to(device=device).contiguous(), v.float().to(device=device).contiguous())


def _ablate(y: torch.Tensor, factors) -> torch.Tensor:
    if factors is None:
        return y
    u, v = factors
    yf = y.float()
    return (yf - (yf @ v) @ u.T).to(y.dtype)


class Qwen4DecoderLayer:
"""
assert s.count("\nclass Qwen4DecoderLayer:\n") == 1
s = s.replace("\nclass Qwen4DecoderLayer:\n", "\n" + helper_cuda, 1)
old = "        self.native_mtp = native_mtp\n        pref = \"mtp.layers.0\" if native_mtp else"
assert s.count(old) == 1
s = s.replace(old, "        self.native_mtp = native_mtp\n        self._ablate_attn = None if native_mtp else _ablation_factors(layer_idx, \"attn\", device)\n        self._ablate_mlp = None if native_mtp else _ablation_factors(layer_idx, \"mlp\", device)\n        pref = \"mtp.layers.0\" if native_mtp else", 1)
old = "        combine = self._combine_native if self.native_mtp or torch.is_grad_enabled() else fused_hc_combine\n        hidden_states = combine(hyper_in, a_out, inj)\n\n        h_in, hyper_in, inj = self.mlp_hc(hidden_states)\n        m_out = self.mlp(h_in)\n"
assert s.count(old) == 1
s = s.replace(old, "        combine = self._combine_native if self.native_mtp or torch.is_grad_enabled() else fused_hc_combine\n        hidden_states = combine(hyper_in, _ablate(a_out, self._ablate_attn), inj)\n\n        h_in, hyper_in, inj = self.mlp_hc(hidden_states)\n        m_out = _ablate(self.mlp(h_in), self._ablate_mlp)\n", 1)
p.write_text(s)
print("patched")
