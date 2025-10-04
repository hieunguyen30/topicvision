# ML-125
Repo for GT Machine Learning project group 125

## 4. Potential Results and Discussion

###. Quantitative Metrics

Our team rely on standard learning metrics to assess the accuracy and robustness of our models. The metrics we use include:

** 1. Accuracy & F1 Score: **

Accuracy measures the overall percentage of images that were correctly classified. 

F1 score provides a balance between Precision and Recall (another metric that we are using), which is useful when some categories appear more often than others.

** 2. Precision and Recall: **
 
Precision measures images that are labelled to belong to a certain category by our model were actually correct.

Recall measures how many correct images in a category were detected by our model.

Together, these two metrics help us understand how often the model is correct, but also when it mislabels or misses images. This is important for reducing critical errors such as misclassifying unsafe content.

** 3. Clustering Evaluation Metrics: **

For unsupervised models like K-means or hierarchical clustering, we use Silhouette Score and the Davies-Bouldin index. While the Silhouette score tells us how well clusters are separated and cohesive, the Davies-Bouldin index indicates tighter and more distinct clusters.

These metrics help us evaluate whether or not the model is making meaningful groupings.

** 4. Computational Efficiency: **

By tracking Training/Inference time and memory usage, especially when using PCA and transfer learning, we will be able to evaluate how sustainable our pipeline is for real-world deployment.

###Project Goals

** 1. Group images **: The project aims to develop a methodology to cluster images and evaluate whether these groupings correspond to meaningful categories, with a Silhouette Score > 0.50.
** 2: Feature-Category Mapping **: The project aims to determine whether specific items or features within an image can accurately indicate its category, with the target of achieving at least 88% accuracy and an 0.80 F1 score

** 3. Multi-Class Classifier ** : The project aims to implement a multi-class classification model that maps image features to categories. 

** 4. Potential Plan **: The project aims to conclude which model is most effective in classifying data. We aim to achieve high recall for unsafe images to minimise false negatives, while also minimising bias.

### Expected Results

For CNNs, especially when combined with transfer learning, we expect them to have the highest accuracy & F1 score. Logistic Regression, on the other hand, will be used as a baseline model, and we expect it to achieve 70-75%. For clustering methods, we expect it to reveal natural groupings within the dataset, which potentially provide useful insights into image structure. Finally, we expect that using Principal Component Analysis(PCA) and data augmentation will speed up the training process, help our models to generalise better, and reduce the risk of overfitting.

