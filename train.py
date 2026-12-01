
import pandas as pd
import joblib
from feature_engineering import add_features
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Load dataset
df = pd.read_csv("loan_approval_data.csv")

# Remove rows with missing target
df = df.dropna(subset=["Loan_Approved"])

# Remove Applicant ID
df = df.drop(columns=["Applicant_ID"])

# Separate input and output
X = df.drop(columns=["Loan_Approved"])
y = df["Loan_Approved"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)



# Numerical columns
num_cols = [
    "Applicant_Income",
    "Coapplicant_Income",
    "Age",
    "Dependents",
    "Existing_Loans",
    "Savings",
    "Collateral_Value",
    "Loan_Amount",
    "Loan_Term",
    "DTI_Ratio_sq",
    "Credit_Score_sq"
]

# Education column
edu_cols = ["Education_Level"]

# Other categorical columns
cat_cols = [
    "Employment_Status",
    "Marital_Status",
    "Loan_Purpose",
    "Property_Area",
    "Gender",
    "Employer_Category"
]

# Numerical preprocessing
num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="mean"))
])

# Education preprocessing
edu_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1
    ))
])

# Categorical preprocessing
cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        drop="first",
        handle_unknown="ignore",
        sparse_output=False
    ))
])

# Combine preprocessing
preprocessor = ColumnTransformer([
    ("num", num_pipe, num_cols),
    ("edu", edu_pipe, edu_cols),
    ("cat", cat_pipe, cat_cols)
])

# Complete ML pipeline
model = Pipeline([
    ("features", FunctionTransformer(add_features, validate=False)),
    ("preprocessor", preprocessor),
    ("scaler", StandardScaler()),
    ("classifier", GaussianNB())
])

# Train model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("\nCRED MATRIX - NAIVE BAYES RESULTS")
print("----------------------------------")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, pos_label="Yes"))
print("Recall:", recall_score(y_test, y_pred, pos_label="Yes"))
print("F1 Score:", f1_score(y_test, y_pred, pos_label="Yes"))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred, labels=["No", "Yes"]))

# Save complete model
joblib.dump(model, "cred_matrix_model.pkl")

print("\nModel saved successfully!")
