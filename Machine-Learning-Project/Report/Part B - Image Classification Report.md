# Part B - Image Classification Report

## 1. Dataset information

We classify 4,317 flower photos into 5 classes using the Flowers Recognition dataset from Kaggle, used as released (raw images in class folders).

- **Source:** [Flowers Recognition (Kaggle)](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition)
- **Classes (5):** daisy, dandelion, rose, sunflower, tulip
- **Image size:** original size varies from image to image (width x height: **[fill from the section 3b output of `image_classification.ipynb`]**); after resizing 64 x 64 x 3 for raw pixels, HOG and color features, and 224 x 224 x 3 for the CNN features

| Class | Images | Share |
| --- | --- | --- |
| daisy | 764 | 17.7% |
| dandelion | 1,052 | 24.4% |
| rose | 784 | 18.2% |
| sunflower | 733 | 17.0% |
| tulip | 984 | 22.8% |
| **Total** | **4,317** | 100% |

The classes are roughly balanced (smallest 733, largest 1,052), and each has well over the 100 images required. The data is split once with a stratified 70% / 15% / 15% split (`random_state = 42`), so every class keeps its proportion in all three sets.

| Set | Images | Use |
| --- | --- | --- |
| Training | 3,021 | fit the models |
| Validation | 648 | choose hyperparameters and the feature set |
| Test | 648 | final evaluation, used once per model |

## 2. Preprocessing and feature extraction

Every image is converted to RGB, resized to a fixed size and scaled to [0, 1]; five feature sets are then built and compared on the validation set, and the CNN features (1,024 dimensions) won by a wide margin.

**Preprocessing steps**

1. **Convert to RGB and resize to 64 x 64.** The photos have different sizes, and a model needs the same number of features for every image. Unreadable files would be skipped and printed; none were (4,317 images loaded = 4,317 in the class folders).
2. **Divide pixel values by 255.** This puts every pixel between 0 and 1 (checked: min 0.0, max 1.0), so no channel dominates the distance or the optimizer.
3. **Stratified 70/15/15 split of the image indices.** The indices are saved, so all models use the same training, validation and test images.
4. **Fit every scaler, normalizer and PCA on the training data only.** They are inside scikit-learn pipelines, so validation and test images only go through `transform`.

We did not use data augmentation or remove outliers: the classes are roughly balanced and the models are compared on the same fixed images.

**Feature sets**

| Feature set | What it describes | Details | Dimension |
| --- | --- | --- | --- |
| Raw pixels | all pixel values | 64 x 64 x 3 flattened (baseline) | 12,288 |
| HOG | edges and shapes | gray image, 9 orientations, 8 x 8 pixel cells, 2 x 2 blocks, L2-Hys | 1,764 |
| Color histogram | color distribution | HSV, 16 hue x 8 saturation x 8 value bins, normalized | 1,024 |
| HOG + color | shape and color together | the two vectors side by side | 2,788 |
| CNN (MobileNet) | what is in the picture | pretrained on ImageNet, used as a fixed feature extractor (not trained), 224 x 224 input, global average pooling | 1,024 |

**Final feature set:** CNN features, 1,024 dimensions. It was chosen by validation accuracy (90.59%, against 55.09% for the next best, HOG + color), not by test accuracy. Flowers differ strongly in color and shape, but photos vary a lot in background, light and scale, which hand-made features capture poorly.

**Model-specific steps** (all fitted on the training set only)

| Model | Steps |
| --- | --- |
| Logistic Regression | StandardScaler (chosen on validation) |
| KNN | L2 normalization of each image vector, then cosine distance |
| K-Means | normalization, PCA to 50 dimensions, normalization again, then K-Means |

## 3. Models and hyperparameters

Every hyperparameter was chosen by accuracy on the validation set (648 images); the test set was not used for any choice. Final values: Logistic Regression with scaling and C = 0.1, KNN with k = 5, and K-Means with 40 clusters.

### Logistic Regression

For each of the 5 feature sets we tried C in {0.001, 0.01, 0.1, 1} (smaller C = stronger regularization), with and without StandardScaler. Raw pixels (12,288 features) are slow, so only C in {0.001, 0.01, 0.1} without scaling was tried. Fixed: `max_iter = 3000`, `random_state = 42`. The table shows the best setting of each feature set.

| Feature set | Scaling | Best C | Validation accuracy |
| --- | --- | --- | --- |
| CNN | yes | 0.1 | 90.59% |
| HOG + color | yes | 0.001 | 55.09% |
| Color histogram | no | 1 | 54.17% |
| Raw pixels | no | 0.001 | 47.53% |
| HOG | no | 0.01 | 40.90% |

Validation accuracy of the winning feature set (CNN) for every setting tried:

| Scaling | C = 0.001 | C = 0.01 | C = 0.1 | C = 1 |
| --- | --- | --- | --- | --- |
| no | 87.65% | 90.28% | 90.12% | 89.97% |
| yes | 89.20% | 90.28% | 90.59% | 90.59% |

C = 0.1 and C = 1 tie with scaling (90.59%); the code keeps the first one, the smaller C, which regularizes more. **Final: CNN features, StandardScaler, C = 0.1.**

### KNN

The input is L2-normalized, the metric is cosine distance, and `weights = "distance"` (closer neighbors vote more). We tried k in {3, 5, 7, 9, 11, 15} on the CNN features.

| k | 3 | 5 | 7 | 9 | 11 | 15 |
| --- | --- | --- | --- | --- | --- | --- |
| Validation accuracy | 89.97% | 91.67% | 91.05% | 91.20% | 90.43% | 90.90% |

**Final: k = 5** (91.67%). Very small k is sensitive to single noisy neighbors, and larger k blurs the border between similar flowers; the differences from k = 5 to 15 are small.

### K-Means

K-Means is unsupervised, so it never sees the labels while learning. The pipeline is normalization, PCA to 50 dimensions, normalization, then K-Means (`n_init = 10`, `max_iter = 300`, `random_state = 42`). To get an accuracy, each cluster is given the most frequent true label among the **training** images inside it. We tried the number of clusters K in {5, 10, 20, 30, 40}.

| K | 5 | 10 | 20 | 30 | 40 |
| --- | --- | --- | --- | --- | --- |
| Validation accuracy | 50.15% | 70.37% | 72.69% | 77.62% | 78.40% |

**Final: K = 40** (78.40%). With K = 5 (one cluster per flower) accuracy is low, because photos of the same flower look very different (close-up, field, different light) and some flowers get no cluster of their own. More clusters let several clusters point to the same flower. The best value is the largest one tried, so a larger K might do slightly better; we stopped at 40 to keep the clusters meaningful (about 75 training images per cluster).

## 4. Results on the test set

Logistic Regression reached 89.51% test accuracy, KNN 89.20% and K-Means 77.47%; the bonus voting ensemble of Logistic Regression and KNN reached 91.67%. All models were evaluated on the same 648 test images, after their hyperparameters were fixed on the validation set.

| Model | Accuracy | Macro F1 | Weighted F1 |
| --- | --- | --- | --- |
| Logistic Regression (CNN features, C = 0.1) | 89.51% | 0.896 | 0.895 |
| KNN (k = 5) | 89.20% | 0.891 | 0.892 |
| K-Means (K = 40, mapped to labels) | 77.47% | 0.769 | 0.774 |
| Voting (LR + KNN), bonus | 91.67% | 0.917 | 0.917 |

### Precision, recall and F1 per class

**Logistic Regression**

| Class | Precision | Recall | F1 | Test images |
| --- | --- | --- | --- | --- |
| daisy | 0.906 | 0.835 | 0.869 | 115 |
| dandelion | 0.882 | 0.943 | 0.911 | 158 |
| rose | 0.876 | 0.906 | 0.891 | 117 |
| sunflower | 0.971 | 0.918 | 0.944 | 110 |
| tulip | 0.865 | 0.865 | 0.865 | 148 |

**KNN**

| Class | Precision | Recall | F1 | Test images |
| --- | --- | --- | --- | --- |
| daisy | 0.911 | 0.887 | 0.899 | 115 |
| dandelion | 0.937 | 0.943 | 0.940 | 158 |
| rose | 0.890 | 0.829 | 0.858 | 117 |
| sunflower | 0.879 | 0.927 | 0.903 | 110 |
| tulip | 0.842 | 0.865 | 0.853 | 148 |

**K-Means**

| Class | Precision | Recall | F1 | Test images |
| --- | --- | --- | --- | --- |
| daisy | 0.857 | 0.678 | 0.757 | 115 |
| dandelion | 0.851 | 0.905 | 0.877 | 158 |
| rose | 0.709 | 0.769 | 0.738 | 117 |
| sunflower | 0.687 | 0.818 | 0.747 | 110 |
| tulip | 0.771 | 0.682 | 0.724 | 148 |

**Voting (LR + KNN), bonus**

| Class | Precision | Recall | F1 | Test images |
| --- | --- | --- | --- | --- |
| daisy | 0.961 | 0.861 | 0.908 | 115 |
| dandelion | 0.916 | 0.962 | 0.938 | 158 |
| rose | 0.886 | 0.932 | 0.908 | 117 |
| sunflower | 0.953 | 0.927 | 0.940 | 110 |
| tulip | 0.886 | 0.892 | 0.889 | 148 |

### K-Means: cluster-to-label mapping and silhouette score

Each of the 40 clusters is assigned the most frequent true label of the training images inside it. The silhouette score on the test images (in the normalized PCA space where K-Means works) is **0.0590**.

| Flower | Clusters mapped to it | Count |
| --- | --- | --- |
| daisy | 0, 1, 18, 22, 23, 26 | 6 |
| dandelion | 3, 4, 12, 14, 15, 16, 19, 34, 35 | 9 |
| rose | 2, 9, 11, 20, 27, 28, 29, 32 | 8 |
| sunflower | 5, 7, 8, 10, 17, 24, 36, 39 | 8 |
| tulip | 6, 13, 21, 25, 30, 31, 33, 37, 38 | 9 |

Every flower has several clusters, which is why accuracy rises when K grows from 5 to 40. A silhouette near 0 means the clusters overlap: they are not well separated and touch each other in feature space.

### Confusion matrices

Rows are the true classes and columns are the predicted classes; numbers outside the diagonal are mistakes. The largest single confusion of each model is: Logistic Regression, daisy predicted as dandelion (12 images); KNN, rose predicted as tulip (15); K-Means, tulip predicted as rose (27); voting, tulip predicted as rose (10).

<img width="2260" height="490" alt="confusion_matrices" src="https://github.com/user-attachments/assets/c0f79c6d-c416-46c4-8502-4320d2e17e71" />


## 5. Comparison and discussion

The voting ensemble is the best model (91.67%), Logistic Regression and KNN are practically tied (89.51% and 89.20%), and K-Means is clearly the weakest (77.47%).

### Which model performed better, and why

- **Logistic Regression vs KNN:** the difference is 0.31 points, which is 2 images out of 648 (580 against 578 correct). This is too small to say that one is better; on a different split the order could change. KNN had the higher validation accuracy (91.67% against 90.59%), Logistic Regression the higher test accuracy.
- **The features matter more than the model.** With raw pixels, HOG or color histograms, Logistic Regression reached only 41% to 55% on validation, against 90.59% with MobileNet features. The pretrained CNN already encodes what a flower looks like, so even a simple linear model or a nearest-neighbor vote separates the classes well.
- **Supervised models beat K-Means by about 12 points.** Logistic Regression and KNN learn from the labels and are trained to separate the 5 flowers. K-Means never sees the labels: it only groups images that look alike overall, and the label is attached afterward by the cluster-to-label mapping. Images of the same flower can fall in different clusters (different background, light, close-up or field), and images of different flowers can share a cluster. The silhouette score of 0.0590 confirms that the clusters overlap strongly, so K-Means needs 40 clusters to reach 77.47%.

### Where the models make mistakes

- **Rose and tulip are the most confused pair.** KNN predicts rose images as tulip 15 times, K-Means predicts tulip images as rose 27 times, and the voting ensemble's largest error is also tulip as rose (10 images). Both flowers often have similar colors and cup-like shapes, which is a likely reason; we did not test this directly.
- **Logistic Regression's largest confusion is daisy predicted as dandelion** (12 images), and daisy has its lowest recall (0.835). Both flowers have round, flat heads and often a yellow center.
- **Tulip is hard for every model** (F1 between 0.724 and 0.889), and it has the second-largest class (148 test images), so these errors also weigh heavily on accuracy.
- **The easiest classes** are sunflower for Logistic Regression (F1 0.944), dandelion for KNN (0.940) and K-Means (0.877), and sunflower for the ensemble (0.940).

### Bonus: soft-voting ensemble (Logistic Regression + KNN)

**How it works.** Both models give a probability for each of the 5 classes. Soft voting averages the two probability vectors and predicts the class with the highest average. It can help when the two models make different mistakes, because a wrong but not confident prediction of one model can be outvoted by the other.

**Result on the same test set:** 91.67% against 89.51% for Logistic Regression and 89.20% for KNN, so 594 correct images against 580 and 578 (+14 and +16). Macro F1 also rises from 0.896 and 0.891 to 0.917. The two base models have different largest errors (daisy as dandelion for Logistic Regression, rose as tulip for KNN), which fits the idea that they partly correct each other.

**Limits.** The ensemble uses equal weights and no tuned parameter, and both models use the same CNN features, so some mistakes are shared (tulip as rose is still the largest error). The gain of about 2 points comes from one test split of 648 images, so it is a clear but modest improvement, not a guaranteed one.

### Limitations

- All results come from one stratified split with `random_state = 42`; we did not repeat the experiment with other splits or cross-validation.
- K-Means was tuned only up to K = 40, and its best value is at the edge of the tried range.

## GUI and contributions

The image tab of the GUI (Streamlit) loads the three saved models, lets the user choose one, and predicts the flower of an uploaded photo with the probability of its prediction; it does not train anything. The first screenshot shows the model selection and the uploaded photo (Logistic Regression, CNN features); the second shows the result for that photo: tulip, with a probability of 99.12%.

<img width="505" height="771" alt="gui screens" src="https://github.com/user-attachments/assets/5dce907c-8da7-4810-bab4-1df26176de4f" />

<img width="474" height="530" alt="gui screens 2" src="https://github.com/user-attachments/assets/fb70773a-7ef0-4f8e-b42b-4545f55ade71" />


| Team member | Contribution to Part B (images) |
| --- | --- |
| [name] | [what this member did] |
| [name] | [what this member did] |
| [name] | [what this member did] |Part B - Image Classification Report
