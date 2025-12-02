# src/plot_topic_f1.py

import numpy as np
import matplotlib.pyplot as plt

topics = [
    "Animals",
    "Clothing",
    "Food",
    "Humans",
    "Music",
    "Nature",
    "Recreation",
    "Religion",
    "Structures",
    "Transportation",
    "Violence",
]

# From baseline_results.txt
baseline_f1 = [
    0.87,  # Animals
    0.74,  # Clothing
    0.69,  # Food
    0.35,  # Humans
    0.82,  # Music
    0.87,  # Nature
    0.67,  # Recreation
    0.75,  # Religion
    0.83,  # Structures
    0.69,  # Transportation
    0.70,  # Violence
]

# From logreg_results.txt
logreg_f1 = [
    0.89,  # Animals
    0.84,  # Clothing
    0.63,  # Food
    0.64,  # Humans
    0.76,  # Music
    0.85,  # Nature
    0.63,  # Recreation
    0.83,  # Religion
    0.81,  # Structures
    0.65,  # Transportation
    0.68,  # Violence
]

x = np.arange(len(topics))
width = 0.35

fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(x - width/2, baseline_f1, width, label="Naive baseline")
ax.bar(x + width/2, logreg_f1, width, label="Logistic regression")

ax.set_ylabel("F1-score")
ax.set_title("Per-topic F1: Naive baseline vs Logistic Regression")
ax.set_xticks(x)
ax.set_xticklabels(topics, rotation=45, ha="right")
ax.set_ylim(0.0, 1.0)
ax.legend()
fig.tight_layout()

plt.savefig("topic_f1_baseline_vs_logreg.png", dpi=300)
plt.show()
