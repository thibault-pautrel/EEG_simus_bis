import json, sys

path = sys.argv[1]
h = json.load(open(path))["round_history"]
v, a = h["global_val_loss"], h["global_val_acc"]
print(f"{path.split('/')[-2]}  {len(v)} rounds")
idx = list(range(min(10, len(v)))) + [len(v) // 4, len(v) // 2, len(v) - 1]
for i in sorted(set(i for i in idx if 0 <= i < len(v))):
    print(f"   round {i+1:>4}  loss {v[i]:.4f}  acc {100*a[i]:.1f}")
