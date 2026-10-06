import re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

pat = re.compile(r"step (\d+): train loss ([\d.]+), val loss ([\d.]+)")
plt.figure(figsize=(8, 5))
for path in sys.argv[1:]:
    rows = [tuple(map(float, m.groups())) for m in map(pat.search, open(path)) if m]
    steps, tr, va = zip(*rows)
    name = path.split("/")[-1].replace(".log", "")
    best = min(range(len(va)), key=lambda i: va[i])
    plt.plot(steps, tr, "--", label=f"{name} train")
    plt.plot(steps, va, label=f"{name} val")
    plt.scatter([steps[best]], [va[best]], zorder=5)
    print(f"{name}: best val = {va[best]:.4f} @ step {int(steps[best])}, final val = {va[-1]:.4f}")
plt.xlabel("step"); plt.ylabel("loss"); plt.legend(); plt.grid(alpha=0.3)
plt.title("Training and validation loss")
plt.savefig("loss.png", dpi=150, bbox_inches="tight")
print("saved loss.png")
