
import json
W = "/opt/lamq/work"
b = json.load(open(W + "/sweep_base.json"))["summary"]; a = json.load(open(W + "/sweep_s1.0q.json"))["summary"]
up = dn = same = n = 0
for k in range(4):
    p = f"dev{k}"
    if p in a:
        for x, y in zip(b[p]["answers"], a[p]["answers"]):
            n += 1; same += x == y
print("dev paired: n", n, "same answers", same, "changed", n - same)
fb = json.load(open(W + "/eval_base.json"))["summary"]["mmlu"]; fa = json.load(open(W + "/eval_abl.json"))["summary"]["mmlu"]
print("fixed200: base", fb["correct"], "s1.0", fa["correct"], "changed answers", sum(x != y for x, y in zip(fb["answers"], fa["answers"])))
