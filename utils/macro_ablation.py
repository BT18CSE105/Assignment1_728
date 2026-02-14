import matplotlib.pyplot as plt

# Hard-coded data
groups = [
    "lexical",
    "sub_word",
    "shape",
    "pattern",
    "structural"
]

f1_drop = [
    0.0377,
    0.0101,
    -0.0009,
    -0.0011,
    -0.0041
]

# Plot
plt.figure(figsize=(6, 4))
plt.bar(groups, f1_drop)
plt.axhline(0)  # baseline reference line
plt.ylabel("F1 Drop")
plt.title("Feature Group Ablation (Baseline F1 = 0.8076)")
plt.tight_layout()
plt.show()
