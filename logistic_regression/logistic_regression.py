# Logistic regression taking in feature probabilities and outputting topics

import json
import glob
import os
import numpy as np
from collections import defaultdict
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)
import joblib
from object_indices import object_indices_dict
from collections import defaultdict
import matplotlib.pyplot as plt

# Map topics

CALTECH_TO_TOPIC = defaultdict()

with open('topics_text.txt', 'r') as f:
    topics = f.read()
    for line in topics.split('\n'):
        split = line.split(':')
        topic = split[0]
        objects = split[1].strip().split()
        for obj in objects:
            CALTECH_TO_TOPIC[obj] = topic


# Yolo index mapping

YOLO_INDEX_TO_CLASS = object_indices_dict

# Map topics to a list of indices for the corresponding classes

def build_topic_index_mapping():
    topic_to_indices = defaultdict(list)
    for index, class_name in YOLO_INDEX_TO_CLASS.items():
        if class_name in CALTECH_TO_TOPIC:
            topic = CALTECH_TO_TOPIC[class_name]
            topic_to_indices[topic].append(index)
    return topic_to_indices
    
# Build the feature vectors and the y (mapping topic to vector)

def build_dataset(records):
    X_list = []
    y_list = []
    paths = []

    for rec in records:
        true_label = rec["true_label"]
        if true_label not in CALTECH_TO_TOPIC:
            continue

        topic = CALTECH_TO_TOPIC[true_label]
        probs = np.array(rec["all_class_probabilities"], dtype=np.float32)

        if probs.shape[0] != 257:
            continue

        X_list.append(probs)
        y_list.append(topic)
        paths.append(rec["image_path"])

    X = np.vstack(X_list)
    y = np.array(y_list)
    paths = np.array(paths)
    return X, y, paths

# Split data into training, validation, and testing

def make_splits(X, y):
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=0.25,  # val = 20% of total
        stratify=y_trainval,
        random_state=42
    )
    return X_train, X_val, X_test, y_train, y_val, y_test

# Train Logistic regression

def train_logreg(X_train, y_train, C=1.0):
    logreg = LogisticRegression(
        solver='lbfgs',
        max_iter=1000,
        C=C,
        class_weight='balanced'
    )
    logreg.fit(X_train, y_train)
    return logreg

# Train Baseline/naive approach

def baseline_predict(X, topic_to_indices, topics):
    """
    For each image:
      score(topic) = mean(probabilities of all classes in that topic)
      predicted_topic = argmax_topic(score(topic))
    """
    preds = []
    for probs in X:
        scores = {}
        for t in topics:
            inds = topic_to_indices[t]
            if len(inds) == 0:
                scores[t] = -1e9  
            else:
                scores[t] = float(np.mean(probs[inds]))
        best_topic = max(scores, key=scores.get)
        preds.append(best_topic)
    return np.array(preds)

# Evaluate

def evaluate(model, X, y, name=""):
    pred = model.predict(X)
    acc = accuracy_score(y, pred)
    f1 = f1_score(y, pred, average="macro")

    print(f"\n=== {name} RESULTS ===")
    print("Accuracy:", acc)
    print("Macro F1:", f1)
    print("\nClassification report:")
    print(classification_report(y, pred))

    return acc, f1

# Importance of each feature for logreg

def inspect_weights(model, f, k=5):

    with open(f, 'w') as output:
            
        output.write("\n=== TOPIC FEATURE IMPORTANCE ===")
        topics = model.classes_
        coef = model.coef_  # shape (num_topics, 257)

        for i, topic in enumerate(topics):
            weights = coef[i]
            top_pos = weights.argsort()[-k:][::-1]
            top_neg = weights.argsort()[:k]

            output.write(f"\nTopic: {topic}")
            output.write("Top POSITIVE classes:")
            for idx in top_pos:
                class_name = YOLO_INDEX_TO_CLASS[idx]
                output.write(f"  {class_name:25s} {weights[idx]:.3f}")

            output.write("Top NEGATIVE classes:")
            for idx in top_neg:
                class_name = YOLO_INDEX_TO_CLASS[idx]
                output.write(f"  {class_name:25s} {weights[idx]:.3f}")

def plot_confusion_matrix(y_true, y_pred, class_names, filename):
    """
    Plot a row-normalized confusion matrix with annotations.

    y_true, y_pred: arrays of topic labels (strings)
    class_names: list of topics in the desired order
    filename: where to save the PNG
    """
    from sklearn.metrics import confusion_matrix
    import numpy as np
    import matplotlib.pyplot as plt

    # Raw confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=class_names)

    # Row-normalize: each row sums to 1
    cm_sum = cm.sum(axis=1, keepdims=True)
    # Avoid division by zero
    cm_sum[cm_sum == 0] = 1
    cm_norm = cm.astype("float") / cm_sum

    fig, ax = plt.subplots(figsize=(8, 6))

    im = ax.imshow(cm_norm, interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.set_ylabel("Proportion of true class", rotation=-90, va="bottom")

    # Axis ticks/labels
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Normalized Confusion Matrix")

    # Annotate cells with values
    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            value = cm_norm[i, j]
            # Only label non-trivial entries
            if value > 0.01:
                text = f"{value:.2f}"
                ax.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    fontsize=6,
                )

    fig.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close(fig)

# Pipeline

def main():
    print("Loading YOLO outputs...")
    with open("yolo_outputs.json", 'r') as f:
        records = json.load(f)

    print("Building dataset...")
    X, y, paths = build_dataset(records)
    print("Dataset:", X.shape, "labels:", y.shape)

    X_train, X_val, X_test, y_train, y_val, y_test = make_splits(X, y)

    output_dir = "results"

    topic_to_indices = build_topic_index_mapping()
    topics = sorted(topic_to_indices.keys())

    y_test_pred_base = baseline_predict(X_test, topic_to_indices, topics)

    base_acc = accuracy_score(y_test, y_test_pred_base)
    base_f1 = f1_score(y_test, y_test_pred_base, average="macro")
    base_report = classification_report(y_test, y_test_pred_base)
    # print("\n=== Naive baseline (avg topic prob) on TEST ===")
    # print("Accuracy:", base_acc)
    # print("Macro F1:", base_f1)
    # print("\nClassification report:")
    # print(base_report)

    with open(os.path.join(output_dir, "baseline_results.txt"), "w") as f:
        f.write("Naive baseline (avg topic prob) on TEST\n")
        f.write(f"Accuracy: {base_acc:.4f}\n")
        f.write(f"Macro F1: {base_f1:.4f}\n\n")
        f.write("Classification report:\n")
        f.write(base_report)

    # Hyperparameter tuning (simple)
    best_C = None
    best_f1 = -1
    for C in [0.01, 0.1, 1, 10]:
        print(f"\nTrying C={C}")
        model = train_logreg(X_train, y_train, C=C)
        _, f1 = evaluate(model, X_val, y_val, f"Val (C={C})")

        if f1 > best_f1:
            best_f1 = f1
            best_C = C

    print("\nBest C found:", best_C)

    # Retrain on train+val
    model = train_logreg(
        np.vstack([X_train, X_val]),
        np.concatenate([y_train, y_val]),
        C=best_C
    )

    # Final test evaluation
    # evaluate(model, X_test, y_test, "Test")
    y_test_pred = model.predict(X_test)

    logreg_acc = accuracy_score(y_test, y_test_pred)
    logreg_f1 = f1_score(y_test, y_test_pred, average="macro")
    logreg_report = classification_report(y_test, y_test_pred)

    k = 5
    with open(os.path.join(output_dir, "logreg_results.txt"), "w") as f:
        f.write("Logistic Regression on TEST\n")
        f.write(f"Accuracy: {logreg_acc:.4f}\n")
        f.write(f"Macro F1: {logreg_f1:.4f}\n\n")
        f.write("Classification report:\n")
        f.write(logreg_report)

        f.write("\n=== TOPIC FEATURE IMPORTANCE ===")
        topics = model.classes_
        coef = model.coef_  # shape (num_topics, 257)

        for i, topic in enumerate(topics):
            weights = coef[i]
            top_pos = weights.argsort()[-k:][::-1]
            top_neg = weights.argsort()[:k]

            f.write(f"\nTopic: {topic}\n")
            f.write("Top POSITIVE classes:\n")
            for idx in top_pos:
                class_name = YOLO_INDEX_TO_CLASS[idx]
                f.write(f"  {class_name:25s} {weights[idx]:.3f}\n")

            f.write("Top NEGATIVE classes:\n")
            for idx in top_neg:
                class_name = YOLO_INDEX_TO_CLASS[idx]
                f.write(f"  {class_name:25s} {weights[idx]:.3f}\n")

    # inspect_weights(model, 'results/logreg_results.txt')
    joblib.dump(model, "logreg_topic_model.pkl")
    print("\nModel saved as logreg_topic_model.pkl")

    plot_confusion_matrix(
    y_test,
    y_test_pred,
    topics,
    "results/logreg_confusion_matrix_normalized.png",
)

if __name__ == "__main__":
    main()
