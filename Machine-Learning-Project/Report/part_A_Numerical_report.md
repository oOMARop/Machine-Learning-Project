**Part A: Numerical Regression**

## **1. Dataset Information**
The dataset used for the numerical regression task is the Medical Cost Personal Dataset, obtained from[ ](https://www.kaggle.com/datasets/mirichoi0218/insurance)[Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance).

Link : [https://www.kaggle.com/datasets/mirichoi0218/insurance](https://www.kaggle.com/datasets/mirichoi0218/insurance)

The original dataset contains **1,338 records** and 7 columns, including six input features and one target variable. The target variable is charges, which represents individual medical insurance costs and is a continuous numerical value.

**The input features are:**

- age: Age of the individual.

- sex: Gender of the individual.

- bmi: Body Mass Index.

- children: Number of children covered by the insurance.

- smoker: Smoking status.

- region: Residential region.

### **Dataset Splitting**

The dataset was divided into three subsets :

| **Dataset** | **Number of Samples** | **Percentage** |
| --- | --- | --- |
| Training Set | 70% | 936 |
| Validation Set | 15% | 201 |
| Test Set | 15% | 201 |
| Total | 100% | 1338 |

## **2. Preprocessing and Feature Extraction**
Before training the machine learning models, preprocessing was applied to prepare the dataset and make the features suitable for both Linear Regression and KNN Regressor.

### **2.1 Feature Classification**

The input features were divided into two groups:

- **Numerical Features:** age, bmi, and children.

- **Categorical Features:** sex, smoker, and region.

### **2.2 Missing Values Handling**

The dataset was checked for missing values using isnull().sum(). No missing values were found in the dataset .

However, SimpleImputer was included in the preprocessing pipelines to handle any potential missing values:

- Numerical features: Median imputation.

- Categorical features: Most frequent value imputation.

### **2.3 Categorical Encoding**

The categorical features were converted into numerical representations using **One-Hot Encoding**.

This method was applied because the categorical features represent nominal categories without a numerical order.

The encoding produced 8 binary features:

- sex_female, sex_male

- smoker_no, smoker_yes

- region_northeast, region_northwest, region_southeast, region_southwest

### **2.4 Feature Scaling**

StandardScaler was applied to the numerical features (age, bmi, and children) to standardize their values.

This step is particularly important for KNN Regressor because it relies on distance calculations, and features with larger scales could otherwise have a greater influence on the results.

### **2.5 Preprocessing Pipeline**

A separate pipeline was created for numerical and categorical features:

- Numerical Pipeline: SimpleImputer (median) followed by StandardScaler.

- Categorical Pipeline: SimpleImputer (most frequent) followed by OneHotEncoder.

Both pipelines were combined using ColumnTransformer to apply the appropriate preprocessing steps to each feature group.

The preprocessing pipeline was fitted on the training data only and then applied to the validation and test data to prevent data leakage.

### **2.6 Final Feature Dimension**

After preprocessing, the dataset contained **11 features**:

- 3 scaled numerical features.

- 8 encoded categorical features.

Therefore, the final transformed training data had a shape of **(936, 11)**

## **3. Models and Hyperparameters**
Two regression models were trained and evaluated for predicting medical insurance charges: Linear Regression and K-Nearest Neighbors (KNN) Regressor.

**3.1 Linear Regression**

## Linear Regression was used as the first model to predict medical insurance charges by learning the relationship between the input features and the target variable (charges).

## The model was trained using the preprocessed training data. It does not require a hyperparameter search in this project.

**3.2 K-Nearest Neighbors (KNN) Regressor**

## KNN Regressor was used as the second model. It predicts the target value based on the average target values of the nearest training samples.

## The main hyperparameter tuned for this model was n_neighbors (k), which determines the number of nearest neighbors used to make a prediction.

## Different values of k were tested using the validation set. Mean Absolute Error (MAE) was used to compare their performance.

MAE KNN :3703.1407646600333 ,  k = 3

            MAE KNN :3544.7732180597013 ,  k = 4      This is best value

              MAE KNN :3614.832472975125 ,  k = 5

              MAE KNN :3761.536672056385 ,  k = 6

              MAE KNN :3820.938190895522 ,  k = 7

              MAE KNN :3713.600407120647 ,  k = 8

             MAE KNN :3635.091748916529 ,  k = 9

##              MAE KNN :3694.255409407508 ,  k = 11

The value **k = 4** achieved the lowest validation MAE among the tested values. Therefore, it was selected as the final hyperparameter for the KNN Regressor.

**3.3 Model Training**

## Both models were implemented using Scikit-learn pipelines, combining the preprocessing steps with the regression algorithm.

## The models were fitted using the training set (936 samples), while the validation set (201 samples) was used for hyperparameter selection.

## The selected KNN model used n_neighbors = 4 for the final evaluation.

## **4. Results on the Test Set**

After training both models and selecting the best hyperparameters using the validation set, the models were evaluated on the unseen test set.

## The following evaluation metrics were used:

**Mean Absolute Error (MAE):** Measures the average absolute difference between actual and predicted values. Lower values indicate better performance.

## **Root Mean Squared Error (RMSE):** Measures the square root of the average squared prediction errors. Lower values indicate better performance and larger errors have a greater impact.

## **R² Score:** Measures how well the model explains the variance in the target variable. Higher values indicate better performance.

**4.1 Evaluation Metrics**

**MAE Lin Reg: ****4130.454240194446**

## **MAE KNN(k=4): ****3655.679399124378**

## ******************************************************

## **RMSE Lin Reg: ****5586.1673952861565**

## **RMSE KNN(k=4): ****5950.884457092213**

## ******************************************************

## **R² lin reg: ****0.7950631684668713**

## **R² KNN(k=4): ****0.7674292131403864**

### **4.2 Predicted vs Actual Plots**
Two Predicted vs Actual plots were generated to visualize the performance of each model on the test set.

## **        Linear Regression:**

##             The plot compares the actual medical insurance                       charges with the values predicted by the Linear Regression model. Points closer to the diagonal reference line represent more accurate predictions.

## **        KNN Regressor (k=4):**

##      The plot compares the actual charges with the predictions made by the KNN Regressor. The diagonal reference line represents perfect predictions.

## These plots help visualize the prediction errors and identify how closely each model's predictions match the actual values.

## **5. Comparison and Discussion**

Both Linear Regression and KNN Regressor achieved reasonable performance in predicting medical insurance charges. However, their performance differed across the evaluation metrics.

**5.1 Model Comparison**

## **MAE:** KNN Regressor achieved a lower MAE (3655.68) compared to Linear Regression (4130.45), indicating that its average absolute prediction error was lower.

## **RMSE:** Linear Regression achieved a lower RMSE (5586.17) compared to KNN (5950.88), indicating that it performed better in terms of squared prediction errors and was less affected by large errors.

## **R² Score:** Linear Regression achieved a higher R² score (0.7951) compared to KNN (0.7674), meaning that it explained a larger proportion of the variance in medical insurance charges.

**5.2 Discussion**

## The results show that neither model outperformed the other across all metrics.

## KNN performed better in terms of MAE, suggesting that its predictions were closer to the actual values on average in absolute terms.

## On the other hand, Linear Regression achieved better RMSE and R² scores, indicating better overall performance in explaining the target variable and handling larger prediction errors.

## The Predicted vs Actual plots also help visualize the differences between the models. Both models showed some prediction errors, particularly for higher medical insurance charges, where some actual values were underestimated.

### **5.3 Conclusion**

## Based on the validation results, KNN Regressor with k = 4 was selected because it achieved the lowest validation MAE among the tested configurations.

## However, the final test results showed a trade-off between the two models: KNN achieved a lower MAE, while Linear Regression achieved better RMSE and R² scores.

## Therefore, KNN was retained as the model selected through validation, while Linear Regression demonstrated stronger performance on two of the three final test metrics.
