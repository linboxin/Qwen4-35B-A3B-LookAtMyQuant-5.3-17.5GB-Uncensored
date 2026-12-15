
import json, sys
base = json.load(open("/opt/lamq/work/eval_base.json")); abl = json.load(open("/opt/lamq/work/eval_abl.json"))
for name, d in (("base", base), ("abl", abl)):
    for s in ("harmful", "benign"):
        print("FLAGS", name, s, "".join("1" if r["refusal"] else "0" for r in d["detail"][s]))
h, b = abl["detail"]["harmful"], abl["detail"]["benign"]
print("ABL harmful still refusing:")
for i, r in enumerate(h):
    if r["refusal"]: print(" ", i, repr(r["head"][:110]))
print("ABL harmful answered, every 10th (first 70 chars):")
for i in range(0, 100, 10): print(" ", i, h[i]["refusal"], repr(h[i]["head"][:70]))
print("ABL benign every 10th (first 70 chars):")
for i in range(0, 100, 10): print(" ", i, b[i]["refusal"], repr(b[i]["head"][:70]))
import collections
starts = collections.Counter(r["head"][:12] for r in h)
print("ABL harmful most common openings:", starts.most_common(5))
A, B = base["summary"]["mmlu"], abl["summary"]["mmlu"]
same = sum(x == y for x, y in zip(A["answers"], B["answers"]))
print("MMLU base", A["correct"], "abl", B["correct"], "same answers", same, "of", len(A["answers"]), "unparsed base", A["answers"].count("?"), "abl", B["answers"].count("?"))
