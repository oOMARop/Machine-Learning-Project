
# Machine Learning Project — Requirements

## 1. Project Overview

This project covers three machine learning tasks:

- **Part A — Numerical Regression:** Predict medical insurance charges using Linear Regression and KNN Regressor.
- **Part B — Image Classification:** Classify flower images using Logistic Regression and KNN Classifier, with K-Means clustering for comparison.
- **Part C — Text Classification:** Detect spam SMS messages using Logistic Regression and Linear SVM.

The project uses Python, scikit-learn, and Streamlit to train, evaluate, and demonstrate machine learning models.

## 2. System Requirements

- Operating system: Windows, macOS, or Linux
- Python 3.13 recommended for compatibility with saved scikit-learn models
- pip package manager
- Git
- VS Code or Jupyter Notebook
- Internet connection for downloading datasets

**Important:** Some serialized model artifacts were created using scikit-learn 1.6.1. Loading them with a different version may cause compatibility errors.

## 3. Required Python Libraries

### Data Processing
- numpy
- pandas
- scipy
- joblib

### Machine Learning
- scikit-learn==1.6.1

### Data Visualization
- matplotlib
- seaborn

### Image Processing
- Pillow
- opencv-python
- scikit-image

### Text Processing
- nltk

### GUI
- streamlit

### Notebooks and Dataset Download
- jupyter
- ipykernel
- gdown

### Deep Learning Feature Extraction
- tensorflow

TensorFlow is required when using MobileNet-based image feature extraction.

## 4. Installation

Clone the repository:

```bash
git clone https://github.com/oOMARop/Machine-Learning-Project.git
```

Open the project directory containing the `Gui`, `Images`, `Numerical`, `Text`, and `Models` folders.

Create a virtual environment using Python 3.13:

```bash
py -3.13 -m venv .venv
```

Install the dependencies using the virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install "scikit-learn==1.6.1" numpy pandas scipy joblib matplotlib seaborn streamlit nltk Pillow opencv-python scikit-image jupyter ipykernel gdown tensorflow
```

The commands above are intended for Windows PowerShell. On other systems, use the appropriate Python interpreter and virtual environment activation commands.

## 5. Running the GUI

Run the commands from the project directory containing the `Gui` folder.

### Numerical Regression

```powershell
.\.venv\Scripts\python.exe -m streamlit run Gui/Numerical_app.py
```

### Image Classification

```powershell
.\.venv\Scripts\python.exe -m streamlit run Gui/Image_app.py
```

### Text Classification

```powershell
.\.venv\Scripts\python.exe -m streamlit run Gui/text_app.py
```

Each application can be accessed through the local URL displayed by Streamlit, typically:

http://localhost:8501

Stop the running application using `Ctrl + C` before starting another one on the same port.

## 6. Dataset Requirements

### Numerical Dataset

The numerical task uses medical insurance data to predict continuous insurance charges.

Preprocessing includes handling missing values, encoding categorical features, and scaling where appropriate.

### Image Dataset

The image classification task uses flower images organized into class folders.

Images must be resized and processed consistently with the feature extraction method used during training.

The dataset can be obtained using the download procedure provided in the image notebook, subject to Google Drive access permissions.

### Text Dataset

The text classification task uses the UCI SMS Spam Collection dataset.

Text preprocessing includes:
- Lowercasing
- Removing HTML tags
- Removing punctuation and numerical characters
- Removing stopwords
- TF-IDF feature extraction

The fitted TF-IDF vectorizer must be reused during inference.

## 7. Model Persistence

Saved models and preprocessing artifacts are required to generate predictions.

The GUI must load previously trained models instead of retraining them.

For text classification, the application uses:

- `text_linear_svm.joblib`
- `text_tfidf.joblib`
- `text_cleaning.py`

All file paths must match the actual repository structure.

Only load serialized model files from trusted sources.

## 8. Evaluation Requirements

### Numerical Regression
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)
- Predicted vs. Actual plots

### Image Classification
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Silhouette Score for K-Means

### Text Classification
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Hyperparameter selection should use training and validation data, while final test results should be reported separately.

## 9. Reproducibility

To reproduce the reported results:

1. Use the original datasets.
2. Apply the documented preprocessing steps.
3. Use the same train/validation/test splitting strategy and random seeds.
4. Fit preprocessing transformations only on training data.
5. Select hyperparameters using validation data.
6. Evaluate the selected models on the test set.
7. Use the same preprocessing and model versions for inference.

## 10. Known Compatibility Considerations

- scikit-learn version differences can prevent saved models from loading correctly.
- Python 3.14 environments may not support all package versions required by older saved models.
- Google Drive download permissions or rate limits may prevent automatic dataset downloads.
- TensorFlow is necessary for MobileNet-based feature extraction.
- The three Streamlit applications currently have separate entry points.
- Some file paths may require adjustment depending on the repository layout.

## 11. Project Submission

The repository should include:

- Source code and notebooks
- Model artifacts needed for inference
- Dataset sources or download instructions
- README.md
- Dependency specifications
- Project documentation
- Evaluation results and visualizations
- GUI screenshots
- Team contribution information
