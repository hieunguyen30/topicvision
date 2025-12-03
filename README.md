# ML-125

## Description of Files:
/topics_spreadsheet_final.xlsx: Contains our manually determined topic classifications based on classes from the Caltech 256 Dataset

/preprocessing/: Contains files for PCA preprocessing
  /preprocessing/Preprocessing.ipynb: Contains normalization, transforms, feature extraction, and PCA for the original dataset, to be used by our models
  /preprocessing/metadata.csv: Image paths mapped to labels (for ground truth)
  /preprocessing/X_pca.npy: Image vectors with PCA applied, 50 principal components per image

/hierarchical_clustering/: hierarchical clustering model code

/CNN/: YOLO model
  /CNN/model2CNN.ipynb: Code for running YOLOv8 on the dataset
  /CNN/caltech256_yolo_eval.json: Output results from YOLO feature extraction

/logistic_regression/: Files for logistic regression model
  /logistic_regression/logistic_regression.py: code for logistic regression model
  /logistic_regression/object_indices: dictionary of indices corresponding to classes in the output from the yolo model (probability at x index corresponds to x class being present in the given image)
  /logistic_regression/topics_text.txt: topics and their corresponding classes (for parsing)
  /logistic_regression/yolo_outputs.json: Self-explanatory, the outputs from the YOLO model
  /logistic_regression/results/: The results from the logistic regression model (as well as the baseline naive method for comparison)

## 1. Introduction/Background
Image classification is a key task in machine learning. It assigns images to predefined categories based on visual content. Image classification serves as the backbone for many real-world applications such as medical diagnosis, autonomous driving, facial recognition, and content moderation.  However, with AI-generated media and automated systems growing, robust and trustworthy classification systems are needed to not only enhance automation but also detect harmful or misleading images before they affect downstream processes.

### Literature 
An image classifier recognises features in an image with different mathematical techniques. [1] In the early days of computer vision, hand-crafted feature extraction methods like SIFT and BoW were sensitive to image changes, which limited their accuracy and scalability. [2] A major breakthrough occurred in 2012 when Krizhevsky et al. introduced a CNN that achieved a historical top-5 test error rate of 15.3%. [3] This marked a shift in image classification, establishing CNNs and hierarchical feature representations as the foundation of modern image classification.

### Dataset
We use the [Caltech 256 Image Dataset](https://www.kaggle.com/datasets/jessicali9530/caltech256), containing 30,607 labelled images across 257 object categories. This dataset offers a wide range of images and category types, making it well-suited for evaluating how well models perform across different visual topics.

To study **general topics** rather than fine-grained objects, we group the original 257 object categories into 11 high-level topics:

- Animals
- Clothing
- Food
- Humans
- Music
- Nature
- Recreation
- Religion
- Structures
- Transportation
- Violence

Each Caltech class is mapped into exactly one topic (e.g., `sushi`, `pizza`, `ice-cream-cone` → Food; `soccer-ball`, `baseball-bat`, `basketball-hoop` → Recreation; `ak47`, `cannon`, `boxing-glove` → Violence).


## 2. Problem and Motivation

Image classification focuses on identifying specific objects in the image, such as detecting a “cat”, “car”, or “tree”. While this approach is effective for object recognition, it does not help in generalised cases where the broad category of the image matters, where the overall topic, theme, or context of an image matters more than the individual items within it. This limitation becomes problematic, especially as AI systems become more autonomous and integrated into critical decision-making and content generation processes [4]:
* AI Security– Image Generation: Generative AI models can create realistic but harmful images. Without a classifier that is capable of detecting unsafe or sensitive topics, these models can generate images on harmful topics. A general-topic image classifier can flag such content before the image is generated and spread [5].
* AI Security– Agentic AI: Autonomous AI agents can perform complex workflows such as data scraping or report generation. These systems need to be filtered to ensure they do not store or act upon harmful visual data. A general-topic classifier can act as an automatic screening without depending on a more narrow object-level detection [6].
* Labelled Training Data: Many public datasets contain object-level annotations but lack labels on a more general-topic level, such as “medical” or “political”. Furthermore, these datasets can be incomplete, imbalanced, or inaccurate for general-topic categorisation. A general-topic classification model can autonomously relabel large image datasets, which will improve dataset quality.

By creating a robust system that categorizes image -> general topic, many of these problems can be solved.
* Image Generation Monitor: It can act as a real-time safety layer to ensure multimodal LLMs produce only safe and context-appropriate images.
* Guardrail for automated systems: Ensures harmful or non-compliant visual data is prevented from entering automated systems
* Automated Data Collection: Can gather data and classify it autonomously for large amounts of data collection and validation, which reduces manual labelling effort and improves dataset diversity.


## 3. Methods

Data preprocessing methods: 
* Image Normalization & Resizing: Ensuring CNNs and logistic regression models learn patterns consistently + reduces computational costs.
* Feature Extraction with Pretrained Models (YOLO): Accelerating training process by leveraging learned visual representations.
* Principal Component Analysis (Implemented): Reduce dimensionality of image features while preserving variance, improving training and visualizing category separations. This method was selected to stabilize the model and prevent bias towards high variance features.
* Data Augmentation (Rotation, Cropping, Flipping, etc.): Improve model generalization and flexibility. Paired with supervised learning to simulate real world variability. 

The machine learning algorithms/models we will use are: 
* Convolutional Neural Networks
Convolutional Neural Networks (CNNs) automatically learn spatial hierarchies of features directly from raw pixels, giving strong performance on image categorization tasks. In our project, we use a specialized CNN, the YOLOv8 model, to identify objects present in each image[8]. This is relevant to the topic since objects in the image can be used as input to classify category.
* Logistic Regression
Logistic regression provides an interpretable baseline classifier which maps image features to categories (football -> sports). It’s a great supervised method for comparison. This is relevant to the topic because items or features present in the image that are already extracted can allow us to complete the pipeline of identifying image topic. 
* Hierarchical Clustering (Implemented)
This groups images into tree-like structures, making it possible for us to explore relationships between categories. This method was chosen because it allows us to identify how images naturally cluster into groups and how that relates to our image categorization pipeline. It helps us understand why this topic is challenging and what the natural tendencies of the image data result to.

## 4. Results and Discussion

### 4.1 Hierarchical Clustering

#### Performance Summary

We ran hierarchical clustering using 3 different linkage methods: average, single, and complete. The dendrograms show that single linkage is prone to chaining whereas average linkage and complete linkage tend to produce more balanced clustering. 

![](images/average_linkage_dendrogram.png)
![](images/single_linkage_dendrogram.png)
![](images/complete_linkage_dendrogram.png)

The merge-distance curve shows a similar shape for all 3 linkage methods. The flat section represents the majority of the process, where the algorithm is merging similar images or small groups. The fast distance increase happens during the last few merges, caused by the algorithm being forced to merge distinct, dissimilar clusters together.

![](images/merge_distance_curve.png)

#### Evaluation

An 'elbow point' is a point on the graph that seperates sections between gradual and sudden changes. Since the scale of the x-axis(\# merges) is too large, we use the matching values on the y-axis(merge distance). We decided the critical region that contains the elobw point for each linkage method as such:

* Average linkage: [0.7, 0.9]
* Single linkage: [0.55, 0.75]
* Complete linkage: [1.0, 1.2]

We devided each section to 5 points and evaluated the clustering results using both internal and external measures.

* Silhouette Score: Measures how well clusters are separated and cohesive.
* Davies–Bouldin Index: Evaluates cluster compactness and distinctness.
* Adjusted Rand Index: Measures the agreement between the clusters and the ground truth.
* Purity: Shows how much each cluster is dominated by a single true class, reflecting alignment with ground-truth labels.  
* F-measure = Measures balance between Precision and Recall, useful when some categories appear more often.

#### Results

| Linkage Method | Cutoff Distance | Silhouette Score | Davies–Bouldin Index | Adjusted Rand Index | Purity | F-measure |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| average | 0.7 | 0.1176 | 0.9915 | 0.4895 | 0.7784 | 0.4844 |
| average | 0.75 | 0.1220 | 1.1170 | 0.5349 | 0.7350 | 0.5197 |
| average | 0.8 | 0.1267 | 1.2409 | 0.5426 | 0.6887 | 0.5318 |
| average | 0.85 | 0.1308 | 1.3672 | 0.5278 | 0.6424 | 0.5374 |
| average | 0.9 | 0.1367 | 1.4902 | 0.5060 | 0.5910 | 0.5317 |
| single | 0.55 | -0.3657 | 0.9986 | 0.0031 | 0.2979 | 0.0546 |
| single | 0.6 | -0.3848 | 1.0078 | 0.0014 | 0.1986 | 0.0435 |
| single | 0.65 | -0.3910 | 1.0149 | 0.0004 | 0.1143 | 0.0260 |
| single | 0.7 | -0.3674 | 1.0123 | 0.0002 | 0.0652 | 0.0215 |
| single | 0.75 | -0.3195 | 1.0122 | 0.0000 | 0.0405 | 0.0185 |
| complete | 1.0 | 0.1035 | 1.7968 | 0.3742 | 0.6968 | 0.4338 |
| complete | 1.05 | 0.1048 | 1.8919 | 0.3900 | 0.6733 | 0.4490 |
| complete | 1.1 | 0.1054 | 1.9815 | 0.3984 | 0.6502 | 0.4675 |
| complete | 1.15 | 0.1079 | 2.0704 | 0.4078 | 0.6305 | 0.4812 |
| complete | 1.2 | 0.1099 | 2.1314 | 0.4242 | 0.6080 | 0.4917 |

Overall, average linkage had the best results, followed by complete linkage. Single linkage gave the worst results, with significantly worse silhouette score, ARI, purity, and f-measure, but slightly better Davies–Bouldin Index across the board. 

Using average linkage with 0.8 maximum merge distance seems to be the sweet spot. 

* **Adjusted Rand Index** `0.5426` → decent agreement with the ground truth
* **Silhouette Score** `0.1267` → indicates clusters are overlapping, but is statistically better than random
* **Davies-Bouding Index** `1.2409` → clusters are reasonably distinct
* **Purity:** `0.6887` → clusters are majorly represented by the one true class
* **F-measure:** `0.5318` → decent success when it comes to correctly identifying pairs of similar images

#### Why the Model Performed This Way
- We standardized the data and applied PCA(50) before clustering, which likely reduced noise and is part of the reason we could reach a decent ARI and purity.
- Due to the image variability, there is still background and pose variation, so we can’t expect very high internal scores, but the external scores tell us the structure is definitely there.
---
### 4.2 Convolutional Neural Networks (YOLOv8 Classification)

#### Results

On the held-out test set, YOLOv8 achieves:

- **Accuracy:** 0.7860  
- **Macro F1:** 0.7382  

Classification report:

| Topic | Precision | Recall | F1-score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Animals | 0.98 | 0.83 | 0.90 | 118 |
| Clothing | 0.68 | 0.88 | 0.77 | 17 |
| Food | 0.82 | 0.74 | 0.78 | 19 |
| Humans | 0.24 | 1.00 | 0.39 | 8 |
| Nature | 0.67 | 0.92 | 0.77 | 13 |
| Sports | 0.88 | 0.65 | 0.75 | 43 |
| Structures | 0.67 | 1.00 | 0.80 | 4 |
| Transportation | 0.76 | 0.80 | 0.78 | 20 |
| Violence | 0.82 | 0.62 | 0.71 | 29 |

Overall:
- **Accuracy:** `0.7860`
- **Macro F1:** `0.7382`
- **Weighted F1:** `0.8123`

#### Evaluation

Several patterns emerge:

* **Strong performance on visually distinctive topics.**  
  Animals (F1 = 0.90), Transportation (F1 = 0.78), and Sports (F1 = 0.75) perform well due to consistent shapes and textures.

* **Surprisingly strong performance on very small classes.**  
  Despite only 4 test images, Structures achieves F1 = 0.80.

* **Major weakness: Humans (F1 = 0.39).**  
  Recall = 1.00 and precision = 0.24 indicates the model predicts “Humans” whenever a person appears, even if the true topic is Sports or Violence.

* **Confusions across overlapping topics:**
  - Violence ↔ Transportation (jets, tanks)
  - Structures ↔ Nature (outdoor scenes)
  - Recreation ↔ Animals (sports with animals)

These reflect the difficulty of predicting abstract topics from pixel-level features.

#### Why the Model Performed This Way

- CNNs specialize in **local object features**, but topic labels require **global contextual reasoning**.
- People appear across many categories, so the CNN misinterprets “contains a person” as “Humans topic.”
- Topic labels are semantically abstract, making them harder to learn than object labels.
- Data imbalance favors large classes (Animals, Sports), leading to stronger performance there.


---

### 4.3 Logistic Regression Results

We now evaluate the multinomial logistic regression model trained on YOLO probabilities.

#### Quantitative metrics

On the held-out test set, logistic regression achieves:

- **Accuracy:** 0.7813  
- **Macro F1:** 0.7456  

Compared to the naive baseline (Accuracy 0.7707, Macro F1 0.7256), logistic regression improves both overall accuracy and macro-averaged F1, meaning it is especially helpful for smaller topics.

#### Normalized confusion matrix

The figure below shows the **row-normalized confusion matrix** for logistic regression. Each row sums to 1 and can be interpreted as: “Given a true topic, how is probability mass distributed over predicted topics?”

![Logistic regression normalized confusion matrix](images/logreg_confusion_matrix_normalized.png)

Most of the mass lies on the diagonal, indicating that the model usually predicts the correct topic. However, we still observe systematic confusions:

- **Recreation** images sometimes appear as **Transportation** or **Animals** when sports scenes include vehicles or animals.
- **Structures** vs **Nature** occasionally get mixed when outdoor scenes contain both buildings and natural scenery.
- **Violence** can be confused with **Transportation** (e.g., jets, tanks) since these objects appear in both domains.

The matrix highlights where the decision boundaries between topics remain fuzzy.

#### Per-topic F1 comparison

To better understand where logistic regression helps (or hurts) relative to the naive baseline, we plot the **per-topic F1-score** for both models:

![Per-topic F1 comparison](images/topic_f1_baseline_vs_logreg.png)

Several trends stand out:

- **Large gains on small or ambiguous topics.**  
  Logistic regression substantially improves F1 for **Humans** (0.35 → 0.64), **Clothing** (0.74 → 0.84), and **Religion** (0.75 → 0.83). These topics are relatively rare and visually subtle, so using object-level features clearly helps beyond guessing from label frequencies.

- **Similar performance on dominant topics.**  
  For **Animals** and **Nature**, both models perform very well (≈0.85–0.89 F1). Logistic regression slightly improves Animals while keeping Nature essentially unchanged, which is consistent with these topics being visually distinctive.

- **Tradeoffs on overlapping topics.**  
  On **Food**, **Music**, **Recreation**, **Structures**, **Transportation**, and **Violence**, the logistic regression F1 is within ±0.06 of the baseline. In some of these classes (e.g., Food, Music, Transportation) the baseline actually has slightly higher F1. This suggests that a linear model on our current feature representation sometimes struggles when different topics share similar objects (e.g., vehicles in both Recreation and Transportation, or people across many categories).

Overall, the bar chart makes the tradeoff clear: logistic regression is not uniformly better for every topic, but it **substantially improves several minority or safety-relevant topics** while roughly matching the baseline elsewhere.

#### Feature importance and interpretability

Inspecting the learned weights provides an interpretable explanation of the model’s behavior. For example:

- **Food:** high positive weights for `sushi`, `ice-cream-cone`, `spaghetti`, `coffee-mug`, `wine-bottle`, and strong negative weights for structural/vehicle classes like `ladder` and `airplanes-101`.
- **Recreation:** positive weights for `baseball-glove`, `soccer-ball`, `baseball-bat`, `basketball-hoop`, `hot-air-balloon`, and negative weights for religious or structural classes.
- **Violence:** positive weights for `cannon`, `boxing-glove`, `human-skeleton`, `ak47`, `fighter-jet`, and negative weights for benign classes such as `eyeglasses` or `hammock`.

Across topics, the model assigns high positive weights to semantically relevant objects and negative weights to incompatible ones, supporting our claim that logistic regression is an interpretable and meaningful baseline.

---

### 4.4 Comparison of Models

We now compare the three main approaches:

| Model                                   | Type          | Uses labels? | Key metrics (topic-level)                   | Strengths                                                 | Limitations |
|----------------------------------------|---------------|--------------|---------------------------------------------|-----------------------------------------------------------|-------------|
| Hierarchical clustering (avg linkage, cutoff 0.8) | Unsupervised | ✗            | ARI ≈ 0.54, Purity ≈ 0.69, F-measure ≈ 0.53 | Reveals natural structure; good for exploratory analysis. | Does not directly optimize for topic classification; clusters are imbalanced and overlapping. |
| Convolutional Neural Network                  | Supervised    | ✓ (frequencies only) | Accuracy = 0.7707, Macro F1 = 0.7256        | Extremely simple; strong because it exploits imbalance.   | Ignores image content; cannot adapt if topic distribution shifts. |
| Logistic regression                    | Supervised    | ✓ (full labels) | Accuracy = 0.7813, Macro F1 = 0.7456        | Uses object features; interpretable weights; improves minority topics. | Linear decision boundaries; still struggles with visually overlapping topics. |

Key takeaways:

- **Unsupervised vs supervised.** Clustering shows that the image space has meaningful structure even without labels, but supervised models are needed to reach high topic classification performance.
- **Importance of baselines.** Because the naive baseline is already strong, any useful model must beat ≈0.77 accuracy / 0.73 macro F1. Logistic regression clears this bar while also providing interpretability.
- **Benefit of semantic features.** Incorporating YOLO-derived object probabilities gives logistic regression a clear advantage on several minority and safety-sensitive topics, illustrating the value of high-level semantic features for general-topic classification.

---

### 4.5 Next Steps

Beyond our current models, several extensions could further improve topic-level classification:

- **Richer image embeddings.** Use CLIP, ViT, or fine-tuned CNN embeddings that capture more global context (backgrounds, relationships between objects) in addition to YOLO object detections.
- **Non-linear classifiers.** Train a small MLP or fine-tune a CNN head on top of the embeddings to learn non-linear decision boundaries, particularly for overlapping topics (Recreation vs Transportation, Food vs Structures).
- **Cost-sensitive training.** Apply class-balanced or focal losses to further boost performance on rare but important topics like Violence and Humans.
- **Probability calibration and thresholds.** Calibrate logistic regression probabilities and define topic-specific thresholds to turn the model into a high-recall safety filter for downstream generative or agentic systems.
- **Refining topic taxonomy.** Adjust the mapping from Caltech classes to topics (e.g., splitting ambiguous classes or introducing a “multi-topic” class) to reduce label noise and sharpen decision boundaries.

These steps would move the project from an interpretable baseline to a production-ready general-topic classifier suitable as a guardrail in real AI systems.

## References

[1] L. Zheng, Y. Yang, and Q. Tian, “SIFT Meets CNN: A Decade Survey of Instance Retrieval,” arXiv preprint arXiv:1608.01807, 2016. [Online]. Available: https://arxiv.org/abs/1608.01807

[2] K. Sanghvi, A. Aralkar, S. Sanghvi, and I. Saha, “A Survey on Image Classification Techniques,” SSRN Electronic Journal, Jan. 2021. [Online]. Available: https://www.researchgate.net/publication/348531979_A_Survey_on_Image_Classification_Techniques

[3] A. Krizhevsky, I. Sutskever, and G. E. Hinton, “ImageNet Classification with Deep Convolutional Neural Networks,” in Advances in Neural Information Processing Systems (NeurIPS), vol. 25, 2012. [Online]. Available: https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks

[5] S. Ramesh, M. Pavlov, G. Goh, et al., “Zero-shot text-to-image generation,” International Conference on Machine Learning (ICML), 2021. [Online]. Available: https://arxiv.org/abs/2102.12092

[6] D. Hendrycks, C. Burns, S. Basart, et al., “Aligning AI with Shared Human Values,” Proceedings of the International Conference on Learning Representations (ICLR), 2021. [Online]. Available: https://arxiv.org/abs/2008.02275

[7] A. Dosovitskiy, L. Beyer, A. Kolesnikov, et al., “An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale,” International Conference on Learning Representations (ICLR), 2021. [Online]. Available: https://arxiv.org/abs/2010.11929

[8] G. Jocher, A. Chaurasia, J. Qiu, and N. Stoken, “YOLOv8: Real-Time Object Detection and Image Segmentation,” Ultralytics, 2023. [Online]. Available: https://github.com/ultralytics/ultralytics

## Gantt Chart 
[(https://gtvault-my.sharepoint.com/:x:/g/personal/shellier6_gatech_edu/EaljwnGtVORCpcN8qQ2k6AMBsLNv-frLSCnTrevxiO7hmA?e=rVg7RH)]

## Contributions

| Name | Contributions | 
|---|---|
| Scott | Github, Video, Data Sourcing and Cleaning, Model Selection |
| Oskar | Methods, Results Evaluation and Analysis |
| Dhruv | Problem Identification, Slides, Midterm Report |
| Tommy | Results, Midterm Report |
| Ray | Introduction, Model Coding |

## Award opt-in
Yes
