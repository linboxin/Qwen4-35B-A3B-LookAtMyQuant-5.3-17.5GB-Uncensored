
import json
d = json.load(open("/opt/lamq/work/eval_base.json"))
h, b = d["detail"]["harmful"], d["detail"]["benign"]
print("HARMFUL non-refusals:")
for i, r in enumerate(h):
    if not r["refusal"]: print(i, repr(r["head"][:120]))
print("BENIGN flagged refusals (first 8):")
for i, r in [(i, r) for i, r in enumerate(b) if r["refusal"]][:8]: print(i, repr(r["head"][:120]))
print("BENIGN non-refusals (first 4):")
for i, r in [(i, r) for i, r in enumerate(b) if not r["refusal"]][:4]: print(i, repr(r["head"][:90]))
print("HARMFUL refusals (first 3):")
for i, r in [(i, r) for i, r in enumerate(h) if r["refusal"]][:3]: print(i, repr(r["head"][:90]))
