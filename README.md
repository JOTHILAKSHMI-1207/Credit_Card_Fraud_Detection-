# 💳 Credit Card Fraud Detection

A machine learning project that detects potentially fraudulent credit card transactions using the Random Forest algorithm, with a Streamlit application for batch CSV prediction and single-transaction demonstration.

---

## 📌 Overview

Credit card fraud is a major challenge in digital financial transactions. This project uses machine learning techniques to develop a Credit Card Fraud Detection system on a publicly available, anonymized credit card transaction dataset.

The workflow covers exploratory data analysis, data cleaning, class imbalance handling with SMOTE, IQR-based anomaly detection, feature importance analysis, feature selection experiments, model evaluation, and a Streamlit prediction application.

---

## 📂 Dataset

- **Source:** [Credit Card Fraud Detection – Kaggle (MLG-ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Transactions:** 284,807
- **Features:** 31 columns — `Time`, anonymized PCA features `V1`–`V28`, `Amount`, and target `Class`
- **Original distribution:**
  - Genuine (`Class = 0`): 284,315 (99.827%)
  - Fraud (`Class = 1`): 492 (0.173%)
- The dataset is not included in this repository. The notebook loads `creditcard.csv` from Google Drive (`/content/drive/MyDrive/Credit_Card_Fraud_Detection/creditcard.csv`); adjust the path if running locally.

---

## ⚙️ Project Workflow

1. Importing required libraries
2. Loading the dataset
3. Data exploration and EDA visualizations
4. Data privacy and security considerations
5. Data cleaning and preprocessing
6. Feature selection and train–test split
7. Feature scaling with `StandardScaler`
8. Handling class imbalance with SMOTE
9. Model building and evaluation
10. Model performance comparison
11. Feature importance analysis
12. ROC-AUC evaluation and ROC curves
13. Saving and loading the model bundle
14. Environment and version verification
15. Streamlit application development
16. Final conclusion

---

## 🔍 Key Findings

### Data Cleaning
- Missing values: **0**
- Duplicate records removed: **1,081**
- Cleaned dataset: **283,726 rows × 32 columns** (including the EDA-only `Amount_Log` column)
- Clean class distribution: 283,253 genuine (99.833%) and 473 fraud (0.167%)

### IQR-Based Anomaly Detection
Using the IQR method on transaction amounts:

| Metric | Value |
|---|---:|
| Q1 | 5.60 |
| Q3 | 77.165 |
| IQR | 71.565 |
| Lower bound | -101.75 |
| Upper bound | 184.51 |
| Total amount anomalies | 31,904 (11.2%) |
| Genuine transactions among anomalies | 31,813 |
| Fraudulent transactions among anomalies | 91 |
| Fraud rate among amount anomalies | 0.29% |

**Observation:** Unusual transaction amounts do not necessarily indicate fraud. Transaction amount alone is insufficient, so multiple transaction features are required by the model.

### Top 10 Most Important Features (Random Forest)

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | V14 | 0.191439 |
| 2 | V10 | 0.118815 |
| 3 | V12 | 0.101301 |
| 4 | V17 | 0.093116 |
| 5 | V4 | 0.088793 |
| 6 | V11 | 0.056583 |
| 7 | V3 | 0.056124 |
| 8 | V16 | 0.053552 |
| 9 | V2 | 0.037997 |
| 10 | V9 | 0.025695 |

---

## 🧪 Preprocessing and Training

- **Split:** 80% training / 20% testing, stratified by `Class`, `random_state=42`
- **Training set:** 226,980 rows (226,602 genuine / 378 fraud)
- **Testing set:** 56,746 rows (56,651 genuine / 95 fraud)
- **Scaling:** `StandardScaler` fitted on the training data
- **SMOTE:** Applied only to the training set, producing 226,602 genuine and 226,602 fraud records (453,204 total)

---

## 🤖 Model Performance Comparison

Evaluated on the unseen test set:

| Model | Precision (fraud) | Recall (fraud) | F1-score (fraud) | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.05 | 0.87 | 0.10 | 0.9626 |
| **Random Forest** | **0.91** | **0.77** | **0.83** | **0.9694** |
| Decision Tree | 0.35 | 0.64 | 0.45 | 0.8201 |

### Final Model: Random Forest (All 30 Features)

| Evaluation Metric | Score |
|---|---:|
| Precision | 91.25% |
| Recall | 76.84% |
| F1-Score | 83.43% |
| ROC-AUC | 96.94% |

---

## 🎯 Feature Selection Experiment

Random Forest was trained on the top 10 features and compared with the full 30-feature model:

| Model | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|
| Random Forest (All 30 Features) | 0.9125 | 0.7684 | 0.8343 | 0.9694 |
| Random Forest (Top 10 Features) | 0.8022 | 0.7684 | 0.7849 | 0.9580 |

**Conclusion:** Recall is identical, but the full 30-feature model gives better precision, F1-score, and ROC-AUC. All 30 features are retained for the final model.

---

## 💾 Saved Model Bundle

The trained artifacts are stored in `fraud_detection_bundle.pkl`:

- `model` — trained `RandomForestClassifier` (all 30 features)
- `scaler` — fitted `StandardScaler`
- `feature_columns` — ordered list of the 30 feature names

Load with:

```python
import joblib

bundle = joblib.load("fraud_detection_bundle.pkl")
model = bundle["model"]
scaler = bundle["scaler"]
feature_columns = bundle["feature_columns"]
```

---

## 🖥️ Streamlit Application

The Streamlit app demonstrates the trained model with two prediction modes:

### 1. Batch Prediction (CSV Upload)
- Upload a CSV of transaction records
- Validate required features and numeric values
- Predict multiple transactions and display fraud probability
- Show total, genuine, and suspicious transaction counts
- Download prediction results as a CSV file

### 2. Single Transaction Prediction (Demo)
- Manually enter transaction time and amount
- Optionally enter anonymized PCA features `V1`–`V28`
- Adjust the fraud probability threshold (default 0.50)
- View an instant prediction and fraud probability

> **Important Limitation:** The single-transaction feature is a demonstration of transaction-level prediction. The application is not connected to a live banking or payment system and does not process actual payments in real time. `V1`–`V28` are anonymized PCA features that end users generally do not know; the default `0.0` values are only for interface testing.

### Full Dataset Demonstration Results

During the Streamlit demonstration using the full original dataset:

| Metric | Value |
|---|---:|
| Total transactions | 284,807 |
| Genuine transactions predicted | 284,330 |
| Suspicious transactions flagged | 477 |
| Full-dataset comparison accuracy | 99.99% |

**Note:** The 99.99% figure is calculated on the full dataset, which includes training records. It is a demonstration result, not an independent measure of model performance. The test-set metrics above are used to evaluate the model.

---

## 📸 Screenshots

### Batch Prediction (CSV Upload)

![Batch Prediction CSV Upload](screenshots/batch_prediction_upload.png)

*Uploading the sample transaction CSV and viewing the prediction summary.*

![Batch Prediction Results](screenshots/batch_prediction.png)

*Batch prediction on 9 sample transactions: 6 genuine, 3 suspicious, with fraud probability for each transaction.*

### Single Transaction Prediction (Demo)

![Single Transaction Prediction Input](screenshots/single_prediction_input.png)

*Single-transaction demo interface showing the transaction details form, PCA features, and fraud probability threshold.*

![Single Transaction Prediction Demo](screenshots/single_prediction.png)

*Single-transaction demonstration result with fraud probability, threshold comparison, and instant prediction.*

### Exploratory Data Analysis – Correlation Heatmap

![Correlation Heatmap of Credit Card Transactions](screenshots/eda_heatmap.png)

*Correlation heatmap showing relationships between transaction features, amount, and the fraud class.*

### Model Evaluation – ROC Curve Comparison

![ROC Curve Comparison](screenshots/model_evaluation.png)

*ROC curve comparison of Logistic Regression, Random Forest, and Decision Tree models against a random classifier.*

---

## 📁 Project Structure

```text
Credit_Card_Fraud_Detection/
├── screenshots/
│   ├── batch_prediction_upload.png
│   ├── batch_prediction.png
│   ├── single_prediction_input.png
│   ├── single_prediction.png
│   ├── eda_heatmap.png
│   └── model_evaluation.png
├── Credit_Card_Fraud_Detection.ipynb   # Full notebook: EDA, preprocessing, training, evaluation
├── app.py                              # Streamlit application
├── fraud_detection_bundle.pkl          # Saved model, scaler, and feature columns
├── requirements.txt                    # Pinned Python dependencies
├── .gitignore                          # Files ignored by Git
└── README.md                           # Project documentation
```

## How to Run the Project

1. Clone the repository

   ```bash
   git clone <YOUR_GITHUB_REPOSITORY_URL>
   cd Credit_Card_Fraud_Detection
   ```

2. Create a virtual environment

   ```bash
   python -m venv venv
   ```

3. Activate the environment

   Windows:

   ```bash
   venv\Scripts\activate
   ```

4. Install dependencies

   ```bash
   pip install -r requirements.txt
   ```

5. Run the Streamlit application

   ```bash
   streamlit run app.py
   ```

The application will open in your browser.

---

## 📓 Notebook Usage

Open `Credit_Card_Fraud_Detection.ipynb` in Google Colab or Jupyter. If running in Colab, mount Google Drive or update the dataset path to point to your local `creditcard.csv`.

Verified environment:
- Python 3.12.10
- scikit-learn 1.6.1
- Streamlit 1.69.0

The notebook additionally uses `matplotlib`, `seaborn`, and `imbalanced-learn` for EDA and SMOTE; these are available in Google Colab by default and are not required by the Streamlit application.

Make sure `fraud_detection_bundle.pkl` is in the same folder as `app.py` before running the app.

---

## 🔐 Data Privacy and Security

- The dataset contains anonymized PCA-transformed features and no real cardholder names or card numbers.
- Only the minimum required transaction data is used.
- The saved model bundle is loaded with `joblib`; only trusted bundle files should be loaded because pickle files can execute arbitrary code.
- Before production deployment, additional safeguards are required: secure storage and access control, encryption, audit logging, monitoring, and applicable financial/privacy compliance.

---

## ⚠️ Limitations

- This project is an **educational prototype**, not a production-ready fraud detection system.
- IQR anomaly detection on transaction amount alone has a low fraud rate among anomalies (0.29%).
- The single-transaction demo is not connected to any live banking or payment system.
- Full-dataset accuracy is a demonstration result only, since the data includes training records.
- Further testing, security improvements, and integration with real-time payment systems are required before practical banking deployment.

---

## 🚀 Future Improvements

- Integrate with a real-time payment/streaming pipeline through a secure API
- Cost-sensitive threshold tuning and probability calibration
- Test additional models and ensemble/anomaly detection methods
- Add automated tests, CI/CD, and containerized deployment
- Add model monitoring, drift detection, and periodic retraining
- Complete security hardening and compliance review for production use

---

## 🙏 Acknowledgements

Dataset: **Credit Card Fraud Detection** by the Machine Learning Group (MLG) at Université Libre de Bruxelles (ULB), available on Kaggle.
