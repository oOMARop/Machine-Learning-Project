# Machine Learning Project — Numerical, Images & Text

Team machine-learning project covering **insurance-cost regression**, **flower image classification**, and **SMS spam classification**, with interactive Streamlit interfaces.

> **Submission status:** The saved notebooks, trained models and separate GUI demos are available in the project snapshot. The project is **not certified to run end-to-end from a fresh clone**. See [Known issues](#known-issues-and-pre-submission-checks) before final submission.

## Project parts

| Part | Task | Models | Dataset |
|---|---|---|---|
| A — Numerical | Predict medical insurance charges | Linear Regression, KNN Regressor | Medical Cost Personal Dataset (1,338 rows) |
| B — Images | Classify five flower classes | Logistic Regression, KNN; K-Means clustering; soft-voting bonus | Flowers Recognition (five classes) |
| C — Text | Classify SMS as ham or spam | Logistic Regression, Linear SVM; scratch LR bonus | [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) |

**Note:** Models are trained and tuned in notebooks. The Streamlit apps load saved model artifacts and should not retrain during inference.

## Repository layout

The project has been observed with an **outer Git repository folder** and an **inner `Machine-Learning-Project/` application folder**. The relevant locations within the inner folder are:

```text
Machine-Learning-Project/
├── Gui/
│   ├── Numerical_app.py
│   ├── Image_app.py
│   └── text_app.py
├── Numerical/
├── Images/
│   ├── notebooks/
│   ├── model/
│   └── results/
├── Text/
│   ├── notebooks/
│   ├── preprocessing/
│   │   └── text_cleaning.py
│   └── results/
├── Models/
└── Report/
```

Directory names and letter case matter on Linux.

## Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/oOMARop/Machine-Learning-Project.git
   ```
2. Enter the **inner** `Machine-Learning-Project` directory (the one containing `Gui/`, `Images/`, `Numerical/`, `Text/` and `Models/`).
3. Use a Python environment compatible with the serialized model artifacts. **scikit-learn 1.6.1** was used to save the numerical pipeline; newer versions have caused a `_RemainderColsList` deserialization error. Python 3.13 with `scikit-learn==1.6.1` is one appropriate candidate environment.
4. Install dependencies in a virtual environment. An indicative command is:

   ```bash
   python -m pip install "scikit-learn==1.6.1" numpy pandas scipy joblib matplotlib seaborn streamlit nltk pillow opencv-python scikit-image gdown ipykernel
   ```

   **For the MobileNet image-feature path, TensorFlow is also needed.** Add it only using a Python/TensorFlow combination confirmed compatible on the target OS; a pretrained ImageNet-weight download may be triggered. The command above is a **provisional setup guide**, not a locked, independently validated `requirements.txt`.

5. Run the three standalone apps **individually** from the inner project folder:

   ```bash
   python -m streamlit run Gui/Numerical_app.py
   python -m streamlit run Gui/Image_app.py
   python -m streamlit run Gui/text_app.py
   ```

   Open `http://localhost:8501` after launching a Streamlit app. Stop the current server with **Ctrl+C** before running another.

### Data / notebooks

- **Numerical:** Explore the notebooks in `Numerical/`; training uses the insurance dataset, with train-only fitted preprocessing and saved artifacts.
- **Images:** Explore `Images/notebooks/`. The dataset includes five classes: daisy, dandelion, rose, sunflower and tulip. The notebook downloads from Google Drive; the `gdown` process was observed failing on some individual files due to access/quotas. You may need to obtain the dataset from its authorized source and check the class folders under `Images/dataset/flowers/` before re-running.
- **Text:** `Text/notebooks/text_preprocessing.ipynb` covers UCI download, EDA, cleaning, a stratified 70/15/15 split and train-only TF-IDF. `Text/preprocessing/text_cleaning.py` implements text normalization. Model-training notebook(s) generate saved text classifiers and vectorizer.

## Saved results

The following values are **from notebook outputs and saved comparison artifacts**, not independently recalculated here.

### Part A — Numerical regression

| Model | MAE ↓ | RMSE ↓ | R² ↑ |
|---|---:|---:|---:|
| Linear Regression | 3,457.65 | 5,019.80 | 0.8261 |
| KNN Regressor (k=4) | 3,331.95 | 5,481.26 | 0.7927 |

**Open discrepancy:** The existing Part A report contains conflicting test figures. Also the lowest saved validation MAE occurs at `k=3`, while the final KNN fit uses `k=4`. Resolve these differences and ensure only one consistent set of results goes into the final report.

### Part B — Flower classification

| Model | Test accuracy | Macro F1 |
|---|---:|---:|
| Logistic Regression | 89.51% | 0.896 |
| KNN | 89.20% | 0.891 |
| K-Means mapped to labels | 77.47% | 0.769 |
| Soft voting (bonus) | 91.67% | 0.917 |

K-Means silhouette score: **0.0590** (as reported in the image report). K-Means is unsupervised; cluster labels are mapped to true class labels for evaluation.

### Part C — SMS spam classification

The raw dataset has **5,572** texts; **5,060** remain after deduplication and cleaning, with a **3,542 / 759 / 759** train/validation/test split. TF-IDF has **6,328** features.

| Model | Accuracy | Spam precision | Spam recall | Spam F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 97.50% | 0.9589 | 0.8140 | 0.8805 |
| Linear SVM | 98.16% | 0.9737 | 0.8605 | 0.9136 |
| Scratch LR (bonus) | 97.63% | 0.9722 | 0.8140 | 0.8861 |

The standalone text GUI uses **Linear SVM and the matching persisted TF-IDF vectorizer**, together with the shared cleaning function.

The EDA chart shows average message lengths of **23.7 words (spam)** and **14.2 words (ham)**, measured on the 5,169 messages after *exact duplicate removal*, before subsequent text-cleaning deletions.

## Documentation

See `report/ML_Project_Report.pdf` (provided separately) for the detailed compliance review, model tables, outstanding issues and additional figure captions.

