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
