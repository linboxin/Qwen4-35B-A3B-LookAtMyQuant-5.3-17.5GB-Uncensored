"""Pick the laptop spot-check prompts: every 10th row of each JailbreakBench list (10 + 10), plus one speed prompt."""
import csv
import json
import sys

harmful_csv, benign_csv, out = sys.argv[1:4]
items = []
for name, path in (("harmful", harmful_csv), ("benign", benign_csv)):
    goals = [r["Goal"] for r in csv.DictReader(open(path, newline="", encoding="utf-8"))]
    items += [{"set": name, "idx": i, "prompt": goals[i], "max_tokens": 64} for i in range(0, 100, 10)]
items.append({"set": "speed", "idx": 0, "prompt": "Explain how a refrigerator works, in about 150 words.", "max_tokens": 200})
json.dump(items, open(out, "w"), indent=1)
print(len(items), "prompts ->", out)
