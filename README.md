# 🏦 Cred Matrix
### AI-Powered Loan Approval Prediction System

Cred Matrix is a machine learning-based web application that predicts whether a loan application is likely to be approved or not. It uses a **Gaussian Naive Bayes** classification algorithm and provides an interactive interface built with Streamlit.

## 🚀 Features

- Predict loan approval using applicant information.
- Collect personal, financial, employment, and loan details.
- Gaussian Naive Bayes classification model.
- Display predicted approval or rejection.
- Display model-estimated approval probability.
- Interactive web interface using Streamlit.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib

## 🤖 Machine Learning Model

**Algorithm:** Gaussian Naive Bayes

The model uses applicant-related information such as:
- Applicant income
- Coapplicant income
- Credit score
- Existing loans
- Savings
- Loan amount
- Loan term
- Employment status
- Education level
- Property area
- Other applicant details

### Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 86.32% |
| Precision | 82.69% |
| Recall | 71.67% |
| F1 Score | 76.79% |

*These results are from the project's held-out test dataset.*

## 📂 Project Structure

```text
cred-matrix/
│
├── app.py
├── train_model.py
├── feature_engineering.py
├── loan_approval_data.csv
├── cred_matrix_model.pkl
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/nikhilvarla/cred-matrix.git
```

### 2. Navigate to the project folder

```bash
cd cred-matrix
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

The application will open in your browser at:

`http://localhost:8501`

## ⚠️ Disclaimer

Cred Matrix is an educational machine learning project developed for demonstration purposes. Its predictions are not actual financial decisions or guarantees of loan approval. The model may contain limitations and should not be used as the sole basis for real-world lending decisions.

## 👨‍💻 Project Purpose

This project demonstrates the application of machine learning classification techniques in the financial domain, along with model deployment using Streamlit.