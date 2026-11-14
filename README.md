# TopicVision: Image Topic Classification

Classifying images into **broad, semantically meaningful topics** (e.g. *Animals*, *Violence*, *Religion*) instead of fine-grained object labels. The motivation is content moderation: sorting images by topic so that misleading, harmful, or inappropriate content can be flagged before it reaches automated systems.

---

## Overview

| | |
|---|---|
| **Dataset** | [Caltech-256](https://data.caltech.edu/records/nyv15-4j048): 30,607 images across 257 object categories (80–827 images each) |
| **Task** | Map a subset of the 257 object categories into **11 high-level topics** and classify images by topic |
| **Topics** | Animals, Clothing, Food, Humans, Music, Nature, Recreation, Religion, Structures, Transportation, Violence |
| **Approaches** | Unsupervised hierarchical clustering · fine-tuned YOLOv8 CNN · logistic regression on YOLO features |

---

## Pipeline

```
Image ──► YOLOv8 (fine-tuned, cls mode) ──► 257-D class probability vector ──► Logistic Regression ──► 11 topic probabilities
```

### 1. Data preprocessing
- Built a mapping from image paths to ground-truth labels, and from the 257 object categories to the 11 topics
- Normalized and transformed images into ResNet-compatible tensors
- Extracted deep features and reduced them with **PCA (50 components)** for clustering

### 2. Hierarchical clustering (unsupervised)
- Agglomerative clustering on PCA features with Euclidean distance and three linkage methods: **average, single, complete**
- Used dendrograms (last 100 merges) and merge-distance curves to find elbow cutoffs
- Single linkage suffers from chaining. Average and complete linkage produce more balanced clusters.

| Linkage | Best cutoff | Adjusted Rand Index | Silhouette | Davies–Bouldin | Purity | F-measure |
|---|---|---|---|---|---|---|
| **Average** | 0.80 | **0.5426** | 0.1267 | 1.2409 | 0.6887 | 0.5318 |
| Complete | 1.20 | 0.4242 | 0.1099 | 2.1314 | 0.6080 | 0.4917 |
| Single | 0.55 | 0.0031 | -0.3657 | 0.9986 | 0.2979 | 0.0546 |

**Takeaway:** average linkage with a 0.8 cutoff is the sweet spot. Clustering recovers real structure in the data, but background noise, pose variation, and image variability limit how cleanly it matches the topics.

### 3. CNN: YOLOv8
- Fine-tuned **YOLOv8** on Caltech-256 in classification (`cls`) mode, producing a full probability distribution over the 257 classes for each test image
- Object-level metrics: macro precision **0.6585**, macro recall **0.5921**, macro F1 **0.5893**, micro F1 **0.6376**
- Mapping predicted objects to topics gives **0.786 topic accuracy**

### 4. Logistic regression on YOLO features
- **Input:** 257-dimensional vector of YOLO class probabilities per image
- **Output:** softmax distribution over the 11 topics. The prediction is the most likely topic.
- **Why:** a simple, fast supervised model with interpretable weights

---

## Results

| Model | Type | Uses labels? | Topic-level metrics |
|---|---|---|---|
| Hierarchical clustering | Unsupervised | No | ARI ≈ 0.54, Purity ≈ 0.69, F ≈ 0.53 |
| Naive topic baseline (object → topic mapping) | Supervised | Yes (frequencies) | Accuracy 0.77, Macro F1 0.73 |
| **Logistic regression (YOLO features)** | Supervised | Yes (full) | **Accuracy 0.78, Macro F1 0.75** |

**Logistic regression helps most on the "hard" topics:**
- Humans: F1 **0.35 → 0.64**
- Clothing: F1 **0.74 → 0.84**
- Religion: F1 **0.75 → 0.83**
- Dominant topics like Animals and Nature stay high (F1 ≈ 0.85–0.89). Food, Music, and Transportation shift by only about ±0.05.

**Common confusions** (from the row-normalized confusion matrix):
- Recreation ↔ Transportation / Animals: sports scenes that include vehicles or animals
- Structures ↔ Nature: outdoor scenes with both buildings and landscapes
- Violence ↔ Transportation: jets, tanks, and similar objects that belong to both

---

## Key takeaways
- Overall gains are modest because most Caltech-256 images contain **one dominant object**, which makes the naive object → topic mapping already near-optimal.
- Logistic regression mainly improves **macro F1 and minority topics** while staying fast and interpretable.
- The remaining errors show where linear boundaries on YOLO features are still ambiguous. Cluttered, multi-object images (closer to real moderation workloads) are the natural next step.

---

## Tech stack
Python · PyTorch · Ultralytics YOLOv8 · scikit-learn (PCA, agglomerative clustering, logistic regression) · SciPy · NumPy · pandas · Matplotlib

---

## Repository structure

```
ML-125/
├── topics_spreadsheet_final.xlsx      # Manual mapping of Caltech-256 classes → 11 topics
├── preprocessing/
│   ├── Preprocessing.ipynb            # Normalization, transforms, feature extraction, PCA
│   ├── metadata.csv                   # Image paths mapped to ground-truth labels
│   └── X_pca.npy                      # Image vectors after PCA (50 components per image)
├── hierarchical_clustering/           # Hierarchical clustering model code
├── CNN/
│   ├── model2CNN.ipynb                # Runs YOLOv8 on the dataset
│   └── caltech256_yolo_eval.json      # YOLO feature extraction results
└── logistic_regression/
    ├── logistic_regression.py         # Logistic regression model
    ├── object_indices                 # Index → class mapping for YOLO outputs
    ├── topics_text.txt                # Topics and their classes (for parsing)
    ├── yolo_outputs.json              # YOLO model outputs
    └── results/                       # Logistic regression + naive baseline results
```

---

## Getting started

1. **Get the data:** download [Caltech-256](https://data.caltech.edu/records/nyv15-4j048) and extract it locally.
2. **Install dependencies:** Python 3 with the packages in the tech stack above (`torch`, `ultralytics`, `scikit-learn`, `scipy`, `numpy`, `pandas`, `matplotlib`, `jupyter`).
3. **Preprocess:** run `preprocessing/Preprocessing.ipynb` to generate `metadata.csv` and `X_pca.npy`.
4. **Cluster:** run the code in `hierarchical_clustering/` on `X_pca.npy` to compare linkage methods and cutoffs.
5. **Run YOLO:** run `CNN/model2CNN.ipynb` to fine-tune YOLOv8 and export per-image class probabilities.
6. **Classify topics:** run `python logistic_regression/logistic_regression.py` to train the topic classifier on the YOLO outputs. Results and the naive baseline comparison are written to `logistic_regression/results/`.

Intermediate outputs (`X_pca.npy`, `yolo_outputs.json`, `caltech256_yolo_eval.json`) are included, so later steps can be run without repeating earlier ones.

---

## Team
Built as a class project for **CS 4641 Machine Learning** at Georgia Tech (Fall 2025) by Team 125:
Dhruv Saxena · Oskar Bringle · Scott Hellier · Tommy Nguyen · Chenyue Wang
