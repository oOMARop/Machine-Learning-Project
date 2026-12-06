# Part B - Image Classification (Flowers)

Classify flower photos into 5 classes (daisy, dandelion, rose, sunflower, tulip) with three models:
**Logistic Regression**, **KNN** and **K-Means** (clustering, mapped to labels), plus a bonus **soft-voting ensemble** (Logistic Regression + KNN).

| Model | Test accuracy |
|---|---|
| Logistic Regression | 89.51% |
| KNN (k = 5) | 89.20% |
| K-Means (40 clusters) | 77.47% (silhouette 0.0590) |
| Voting (LR + KNN), bonus | 91.67% |

All numbers are computed on the same held-out test set (648 images) and come from the saved models.

## Dataset

- **Flowers Recognition (Kaggle)** - https://www.kaggle.com/datasets/alxmamaev/flowers-recognition
- 4,317 images, 5 classes: daisy 764, dandelion 1052, rose 784, sunflower 733, tulip 984.
- The dataset is not uploaded to the repository (too large). Download it from the link above and unzip it so that the class folders are in `Images/dataset/flowers/`:

```
Images/dataset/flowers/
    daisy/  dandelion/  rose/  sunflower/  tulip/
```

## Repository layout (image part)

```
Images/
    notebooks/                     <- the 4 notebooks (run in this order)
        image_classification.ipynb
        knn.ipynb
        kmeans.ipynb
        comparison.ipynb
    dataset/flowers/               <- downloaded dataset (not committed)
    preprocessing/features.npz     <- saved features + the train/val/test split
    model/                         <- Logistic Regression model + preprocessing info
    results/                       <- CSV results (lr, knn, kmeans, comparison)
Models/Images/
    knn/                           <- KNN model + info
    kmeans/                        <- K-Means model + cluster mapping
```

The notebooks use relative paths (`../preprocessing`, `../model`, `../../Models/Images/...`), so keep this layout, or change the paths in the "Settings" cell of each notebook.

## Installation

Python 3.10 or newer is recommended.

```bash
pip install -r requirements.txt
```

`requirements.txt` must contain at least: `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `scikit-image`, `opencv-python`, `pillow`, `joblib`, `tensorflow` and `streamlit` (or the GUI library you use).

The first run of `image_classification.ipynb` downloads the MobileNet ImageNet weights (about 17 MB), so it needs an internet connection once.

## How to run

Run the notebooks **in this order**, from the `notebooks` folder (each one needs the files saved by the previous ones):

1. `image_classification.ipynb` - loads and resizes the images, builds 5 feature sets (raw pixels, HOG, HSV color histogram, HOG + color, MobileNet CNN features), tunes Logistic Regression on the validation set, picks the best feature set, tests it once, and saves `features.npz` and the Logistic Regression model.
2. `knn.ipynb` - tunes `k` on the validation set, tests once, saves the KNN model.
3. `kmeans.ipynb` - tunes the number of clusters on the validation set, maps clusters to flowers, reports accuracy and silhouette score, saves the model and the cluster mapping.
4. `comparison.ipynb` - loads the three saved models, compares them on the same test set (accuracy, precision / recall / F1 per class, confusion matrices, most confused classes), adds the voting ensemble, and saves CSV tables.

Reproducibility: every split and model uses `random_state = 42`, so the same results are obtained on each run.

## How the data is split

Stratified **70% train (3,021) / 15% validation (648) / 15% test (648)**. The split indices are saved in `features.npz`, so all notebooks use exactly the same images. Every hyperparameter is chosen on the validation set only; the test set is used once per model at the end. Scalers, PCA and normalizers are fitted on the training data only (they are inside scikit-learn pipelines).

## GUI

The GUI loads the saved models (it does not train anything) and has an image tab where you upload a flower photo and get the prediction.

```bash
# replace with the real file name of your GUI
streamlit run gui/app.py
```

The saved models must exist first, so run the four notebooks before launching the GUI.

## Saved files used by the GUI

| File | Content |
|---|---|
| `Images/model/logistic_regression_model.pkl` | final Logistic Regression pipeline |
| `Images/model/preprocessing_info.pkl` | image size, classes, feature set name, scaling, `C` |
| `Models/Images/knn/knn_model.pkl` | final KNN pipeline |
| `Models/Images/kmeans/kmeans_model.pkl` and `kmeans_info.pkl` | K-Means pipeline and the cluster-to-flower mapping |
