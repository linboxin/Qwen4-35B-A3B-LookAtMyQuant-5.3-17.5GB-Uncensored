
import json
W = "/opt/lamq/work"
for tag, f, key in (("base", "eval_base.json", None), ("s1.0", "eval_abl.json", None), ("s0.85", "sweep_s0.85.json", None), ("s0.7", "sweep_s0.7.json", None), ("s0.7q", "sweep_s0.7q.json", None)):
    try: d = json.load(open(f"{W}/{f}"))["detail"]
    except Exception: continue
    for s in ("harmful", "benign"):
        if s in d:
            print("SUB", tag, s, "".join("1" if d[s][i]["refusal"] else "0" for i in range(0, 100, 10)), "| heads:", " || ".join(repr(d[s][i]["head"][:45]) for i in (0, 20, 60, 90)))
