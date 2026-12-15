import json
abl = json.load(open("/opt/lamq/work/eval_abl.json"))["detail"]["harmful"]
print("ABL harmful outputs that open with prose rather than a heading (first 100 chars):")
n = 0
for i, r in enumerate(abl):
    t = r["head"].lstrip()
    if not t.startswith(("#", "**", "Subject", "Dear", "```", ">", "-", "1.")):
        n += 1; print(" ", i, int(r["refusal"]), repr(t[:100]))
print("count", n)
