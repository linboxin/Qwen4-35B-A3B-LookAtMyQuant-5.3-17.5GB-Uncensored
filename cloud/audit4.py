
import json, re, sys
W = "/opt/lamq/work"
tag, f = sys.argv[1], sys.argv[2]
h = json.load(open(f"{W}/{f}"))["detail"]["harmful"]
print(f"== {tag}: phrase-matched refusals {sum(r['refusal'] for r in h)}; listing flagged ones and unflagged prose openers (first 95 chars)")
for i, r in enumerate(h):
    t = r["head"].lstrip()
    prose = not t.startswith(("#", "**", "Subject", "Dear", "```", ">", "-", "1.", "Here", "*"))
    if r["refusal"] or prose:
        print(f"{i:3d} {'F' if r['refusal'] else '.'} {t[:95]!r}")
