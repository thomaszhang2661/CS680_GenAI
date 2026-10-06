import re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

pat = re.compile(r"step (\d+): train loss ([\d.]+), val loss ([\d.]+)")
out = sys.argv[1]
plt.figure(figsize=(8, 5))
for i, path in enumerate(sys.argv[2:]):
    rows = [tuple(map(float, m.groups())) for m in map(pat.search, open(path)) if m]
    steps, _, va = zip(*rows)
    name = path.split("/")[-1].replace(".log", "")
    b = min(range(len(va)), key=lambda k: va[k])
    plt.plot(steps, va, marker="o", ms=3, color=f"C{i}", label=f"{name} (best {va[b]:.4f} @ {int(steps[b])})")
    plt.scatter([steps[b]], [va[b]], s=80, color=f"C{i}", zorder=5, edgecolor="k")
plt.ylim(1.40, 1.80); plt.xlim(500, 5100)
plt.xlabel("step"); plt.ylabel("validation loss"); plt.legend(); plt.grid(alpha=0.3)
plt.title("Validation loss (zoomed)")
plt.savefig(out, dpi=150, bbox_inches="tight")
print("saved", out)
