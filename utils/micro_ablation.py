import matplotlib.pyplot as plt

# Hard-coded data
features = [
    "-1:word.lower()",
    "word.has_digit",
    "word.istitle()",
    "word.lower()",
    "+1:word.lower()",
    "word[-3:]",
    "word[-2:]",
    "-2:word.lower()",
    "word[:3]",
    "+2:word.lower()",
    "word[:2]",
    "word.isdigit()",
    "word.isupper()",
    "word.length",
    "word.has_hyphen",
    "+1:word.istitle()",
    "word.has_dot",
    "word.isalpha()",
    "BOS",
    "EOS",
    "bias",
    "word.all_caps",
    "word.proper_case",
    "-1:word.istitle()"
]

f1_drop = [
    0.0642, 0.0484, 0.0424, 0.0408, 0.0344,
    0.0310, 0.0244, 0.0162, 0.0146, 0.0116,
    0.0110, 0.0069, 0.0068, 0.0058, 0.0033,
    0.0031, 0.0023, 0.0005, 0.0000, 0.0000,
    0.0000, 0.0000, 0.0000, -0.0004
]

# Combine and get top 10
data = list(zip(features, f1_drop))
top10 = sorted(data, key=lambda x: x[1], reverse=True)[:10]

top_features = [x[0] for x in top10]
top_scores = [x[1] for x in top10]

# Plot
plt.figure(figsize=(7, 6))
plt.barh(top_features, top_scores)
plt.xlabel("Average F1 Drop")
plt.title("Top 10 Permutation Feature Importance")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()
