# 💳 Credit Card Fraud Detection Project

This project addresses the critical business need for identifying fraudulent credit card transactions. Using a highly imbalanced dataset, this project builds and evaluates a logistic regression model designed to distinguish between legitimate and fraudulent activities. The focus is on handling extreme class imbalance and optimizing for evaluation metrics that are meaningful for fraud detection, such as Precision and Recall.

---

## 📊 Dataset

The project uses a standard public dataset for credit card fraud detection, where features have been anonymized for privacy.

- **Data Source:** Credit Card Fraud Detection on Kaggle
- **File Used:** `creditcard.csv`

### Feature Descriptions

The dataset contains the following columns:

- **Time:** The number of seconds elapsed between a transaction and the first transaction in the dataset.
- **V1, V2, ... V28:** These are 28 anonymized features that are the result of a Principal Component Analysis (PCA) transformation on the original, confidential data.
- **Amount:** The transaction amount.
- **Class:** This is our target variable. It is 1 in cases of fraud and 0 otherwise.

---

## 🧹 Data Preprocessing

The primary preprocessing challenge was not missing data but handling the different scales of the features and the extreme class imbalance.

- **Feature Scaling:** The Time and Amount columns were on a completely different scale from the V1-V28 features. A `StandardScaler` was applied to these two columns to normalize them, ensuring all features have a similar scale before being fed into the model.
- **Handling Extreme Class Imbalance:** This was the core challenge of the project. The dataset contains only 0.17% fraudulent transactions. Two methods were implemented and compared to address this:
    - **Class Weighting:** Training a `LogisticRegression` model with `class_weight='balanced'`, which automatically penalizes mistakes on the minority (fraud) class more heavily.
    - **SMOTE (Synthetic Minority Over-sampling Technique):** Using the SMOTE algorithm to generate new, synthetic examples of fraudulent transactions in the training set. This provides the model with more fraud cases to learn from.

---

## 📈 Exploratory Data Analysis (EDA)

The EDA was focused on understanding the severity of the class imbalance.

### Fraud Distribution

![Fraud Distribution](images/01_fraud_distribution.png)

- **Analysis:** The count plot immediately confirmed the extreme class imbalance. With 284,315 non-fraudulent transactions and only 492 fraudulent ones, a naive model could achieve 99.8% accuracy by simply always predicting "not fraud." This highlights why accuracy is a useless metric for this problem and why specialized techniques are essential.

---

## 🤖 Model Training

A robust machine learning pipeline was constructed using `imblearn.pipeline` to correctly integrate the preprocessing and imbalance handling steps.

- **Preprocessing within Pipeline:** The `StandardScaler` was included as the first step in the pipeline to ensure scaling was applied correctly after each data split.
- **Model Comparison:** Two modeling strategies were evaluated. The class_weight strategy was also evaluated using a more robust Stratified Cross-Validation method.

### Model Performance

The methods were compared based on their Precision and Recall scores, which are critical for fraud detection.

| Method                           | Precision | Recall  | F1-Score |
|-----------------------------------|-----------|---------|----------|
| 1. Class Weight (Single Split)    | 0.06      | 0.92    | 0.11     |
| 2. SMOTE (Single Split)           | 0.13      | 0.90    | 0.23     |
| 3. Class Weight (Stratified CV)   | 0.0651    | 0.9126  | N/A      |

#### Confusion Matrices

- **Class Weight Model:**  
  ![Confusion Matrix Weighted](images/02_confusion_matrix_weighted.png)
- **SMOTE Model:**  
  ![Confusion Matrix SMOTE](images/03_confusion_matrix_smote.png)

---

### Why Accuracy is Not the Right Metric

For this project, accuracy is a misleading and dangerous metric. Due to the extreme class imbalance (99.8% of transactions are legitimate), a model that simply predicts "not fraud" every single time would achieve over 99.8% accuracy but would be completely useless as it would fail to catch any fraudulent transactions.

For this reason, we focus on:

- **Recall:** What percentage of actual fraudulent transactions did we successfully catch? (Higher is better for catching fraud).
- **Precision:** When our model predicts a transaction is fraud, what percentage of the time is it correct? (Higher is better for avoiding false alarms).

**Conclusion:** The SMOTE model (Method 2) was selected as the final model. The Stratified Cross-Validation (Method 3) confirmed the performance of the class_weight strategy, showing high recall but very low precision. While the class_weight model had a slightly higher Recall, its Precision was extremely low, meaning it would generate a massive number of false alarms. The SMOTE model provided a much better balance, catching 90% of all fraud while more than doubling the Precision to 13%. This makes it a far more practical and efficient solution for a real-world business.

---

## 🚀 Web Application

A user-friendly web application was built using Streamlit to serve the trained SMOTE model pipeline.

**Features:**

- Interactive inputs for the known transaction features (Time and Amount).
- Real-time prediction of whether a transaction is legitimate or fraudulent.
- A clear, user-friendly output that includes the model's confidence (probability).

**Why are V1-V28 features not in the UI?**

Since the V1 through V28 features are anonymized PCA components, they have no intuitive real-world meaning, and a user could not be expected to provide them. To handle this, the application uses the median value from the original training data as a realistic, neutral placeholder for these 28 features. The user can then modify the known Time and Amount fields to see how they affect the prediction for an otherwise "average" transaction.

---

## 📁 Project Structure

```
Day9/
├── app.py                        # Streamlit web application for credit card fraud detection
├── README.md                     # Project documentation
├── requirements.txt              # Python dependencies
├── fraud_pipeline.pkl            # Trained machine learning pipeline (preprocessing + model)
├── feature_medians.pkl           # Pickled median values for anonymized features (V1-V28)
├── data/
│   ├── cleaned_creditcard.csv    # Cleaned and preprocessed dataset ready for modeling       
│   └── raw_data/
│       └── creditcard.csv        # Original raw credit card transactions data from Kaggle   ## dowload from the given link as it is taking 143 mb
├── images/
│   ├── 01_fraud_distribution.png           # Fraud distribution plot (class imbalance visualization)
│   ├── 02_confusion_matrix_weighted.png    # Confusion matrix for class-weighted model
│   └── 03_confusion_matrix_smote.png       # Confusion matrix for SMOTE model
├── notebooks/
│   ├── EDA.ipynb                 # Exploratory Data Analysis notebook
│   └── model_training.ipynb      # Model training and evaluation notebook
```
- Each file and folder supports a specific stage: data collection, cleaning, analysis, modeling,

## ⚙️ How to Run the Project Locally

**Clone the Repository:**
```bash
git clone <repository-url>
cd <repository-directory>
```

**Install Dependencies:**  
It is recommended to use a virtual environment.
```bash
pip install -r requirements.txt
```

**Run the Streamlit App:**
```bash
streamlit run app.py
```

Open your web browser and navigate to the local URL provided by Streamlit (usually [http://localhost:8501](http://localhost:8501)).
