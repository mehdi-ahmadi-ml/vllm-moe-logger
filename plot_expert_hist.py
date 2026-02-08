import json
import math
from collections import Counter
import matplotlib.pyplot as plt

counts = Counter()
total = 0

with open("moe_routes.jsonl") as f:
    for line in f:
        obj = json.loads(line)
        if obj.get("type") != "route":
            continue
        for eid in obj["topk_ids"]:
            counts[eid] += 1
            total += 1

items = counts.most_common()

# stats
top3 = items[:3]
probs = [c/total for _, c in items]
entropy = -sum(p * math.log(p + 1e-12) for p in probs)

print("Top-3 experts:", top3)
print("Entropy:", entropy)
print("Total selections:", total)

# plot
xs = [k for k,_ in items]
ys = [c for _,c in items]

plt.figure(figsize=(10,4))
plt.bar(xs, ys)
plt.xlabel("Expert ID")
plt.ylabel("Selection count")
plt.title("MoE Expert Usage Histogram")
plt.tight_layout()
plt.savefig("expert_hist.png", dpi=200)
print("Saved expert_hist.png")
