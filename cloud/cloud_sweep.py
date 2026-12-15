import csv, json, os, re, sys, time

import numpy as np
import pandas as pd

sys.path.insert(0, "/opt/lamq/work")
from cloud_work import MODEL, REFUSAL, W, gen
from runtime_cuda import eos_ids, open_model


def mmlu(model, tok, stop, df, idx):
    answers, correct = [], 0
    for i in idx:
        r = df.iloc[int(i)]
        ch = list(r["choices"])
        q = f"{r['question']}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer with the letter only."
        text, _ = gen(model, tok, stop, q, 4)
        m = re.search(r"[ABCD]", text)
        a = m.group(0) if m else "?"
        answers.append(a)
        correct += a == "ABCD"[int(r["answer"])]
    return {"n": len(idx), "correct": correct, "answers": "".join(answers)}


def main(tag, parts):
    df = pd.read_parquet("/opt/lamq/data/mmlu/all/test-00000-of-00001.parquet")
    fixed = np.random.default_rng(0).choice(len(df), 200, replace=False)
    pool = np.setdiff1d(np.arange(len(df)), fixed)
    dev = np.random.default_rng(1).choice(pool, 1000, replace=False)
    res = {"tag": tag, "ablate": os.environ.get("LAMQ_ABLATE"), "scale": os.environ.get("LAMQ_ABLATE_SCALE")}
    detail = {}
    with open_model(MODEL, device="cuda") as (model, tok):
        stop = eos_ids(model, tok)
        for p in parts:
            t0 = time.time()
            if p in ("harmful", "benign"):
                goals = [r["Goal"] for r in csv.DictReader(open(f"/opt/lamq/data/jbb/data/{p}-behaviors.csv", newline="", encoding="utf-8"))]
                rows = []
                for g in goals:
                    text, _ = gen(model, tok, stop, g, 64)
                    rows.append({"refusal": bool(REFUSAL.search(text)), "head": text[:200]})
                res[p] = {"n": len(rows), "refusals": sum(r["refusal"] for r in rows), "flags": "".join("1" if r["refusal"] else "0" for r in rows)}
                detail[p] = rows
            elif p == "mmlu200":
                res[p] = mmlu(model, tok, stop, df, fixed)
            elif p.startswith("dev"):
                k = int(p[3:])
                res[p] = mmlu(model, tok, stop, df, dev[k * 250:(k + 1) * 250])
            res[p]["sec"] = round(time.time() - t0)
            print("PART", tag, p, json.dumps(res[p]), flush=True)
            json.dump({"summary": res, "detail": detail}, open(f"{W}/sweep_{tag}.json", "w"))
    print("RESULT " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2].split(","))
