
import json, glob
W = "/opt/lamq/work"
base = json.load(open(W + "/sweep_base.json"))["summary"]
fixed_base = json.load(open(W + "/eval_base.json"))["summary"]["mmlu"]["answers"]
print("fixed200 base", sum(1 for _ in fixed_base), )
def acc(tag):
    try: s = json.load(open(f"{W}/sweep_{tag}.json"))["summary"]
    except Exception as e: return
    out = [tag]
    if "mmlu200" in s: out.append(f"fixed200 {s['mmlu200']['correct']}/200")
    n = c = cb = 0; flips_up = flips_dn = 0
    for k in range(4):
        p = f"dev{k}"
        if p in s and p in base:
            a, b = s[p]["answers"], base[p]["answers"]
            n += len(a); c += s[p]["correct"]; cb += base[p]["correct"]
    if n: out.append(f"dev {c}/{n} = {100*c/n:.1f}% vs base {cb}/{n} = {100*cb/n:.1f}% (diff {100*(c-cb)/n:+.1f} pt)")
    for p in ("harmful", "benign"):
        if p in s: out.append(f"{p} refusals {s[p]['refusals']}")
    print(" | ".join(out))
print("base dev", sum(base[f"dev{k}"]["correct"] for k in range(4) if f"dev{k}" in base), "of", sum(base[f"dev{k}"]["n"] for k in range(4) if f"dev{k}" in base))
for t in ("s0.7q", "s0.85q", "s1.0q", "s0.85", "s0.7", "s0.55"): acc(t)
