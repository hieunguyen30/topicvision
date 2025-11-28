# ML-125

## 1. Introduction/Background
Image classification is a key task in machine learning. It assigns images to predefined categories based on visual content. Image classification serves as the backbone for many real-world applications such as medical diagnosis, autonomous driving, facial recognition, and content moderation.  However, with AI-generated media and automated systems growing, robust and trustworthy classification systems are needed to not only enhance automation but also detect harmful or misleading images before they affect downstream processes.

### Literature 
An image classifier recognises features in an image with different mathematical techniques. [1] In the early days of computer vision, hand-crafted feature extraction methods like SIFT and BoW were sensitive to image changes, which limited their accuracy and scalability. [2] A major breakthrough occurred in 2012 when Krizhevsky et al. introduced a CNN that achieved a historical top-5 test error rate of 15.3%. [3] This marked a shift in image classification, establishing CNNs and hierarchical feature representations as the foundation of modern image classification.

### Dataset
We will use the [Caltech 256 Image Dataset](https://www.kaggle.com/datasets/jessicali9530/caltech256), containing 30,607 labelled images across 257 object categories. This dataset offers a wide range of images and category types, making it well-suited for evaluating how well models perform across different visual topics.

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
CNNs automatically learn spatial hierarchies of features by directly capturing from raw pixels and give us strong performance in categorization tasks. This will be based on a specialized CNN, the YOLOv8 model, and will identify objects present in the image [8]. This is relevant to the topic since objects in the image can be used as input to classify category.
* Logistic Regression
Logistic regression provides an interpretable baseline classifier which maps image features to categories (football -> sports). It’s a great supervised method for comparison. This is relevant to the topic because items or features present in the image that are already extracted can allow us to complete the pipeline of identifying image topic. 
* Hierarchical Clustering (Implemented)
This groups images into tree-like structures, making it possible for us to explore relationships between categories. This method was chosen because it allows us to identify how images naturally cluster into groups and how that relates to our image categorization pipeline. It helps us understand why this topic is challenging and what the natural tendencies of the image data result to.

## 4. Results and Discussion

### Visualizations

### Hierarchical Clustering

#### Method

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

#### Next Steps
- Compare with K-means on these PCA features to see whether a partitioning method gives a higher silhouette score on this dataset.
- Move to supervised models (logistic regression / CNN features) using these same features to meet our project’s overall goal of high-recall image → topic classification.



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