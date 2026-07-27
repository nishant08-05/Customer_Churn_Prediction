import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# ==========================
# Load Dataset
# ==========================

data = pd.read_csv("Dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("Dataset Loaded Successfully!\n")
print(data.head())

# ==========================
# Data Cleaning
# ==========================

# Remove customerID
data = data.drop("customerID", axis=1)

# Convert TotalCharges to numeric
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")

# Fill missing values
data["TotalCharges"] = data["TotalCharges"].fillna(data["TotalCharges"].median())

# Remove extra spaces from all string columns
for col in data.select_dtypes(include="object").columns:
    data[col] = data[col].str.strip()

# ==========================
# Encode Categorical Columns
# ==========================

label_encoders = {}

categorical_columns = data.select_dtypes(include="object").columns

for column in categorical_columns:
    le = LabelEncoder()
    data[column] = le.fit_transform(data[column])
    label_encoders[column] = le

print("\nData Types After Encoding:\n")
print(data.dtypes)

# ==========================
# Features & Target
# ==========================

X = data.drop("Churn", axis=1)
y = data["Churn"]

# ==========================
# Split Dataset
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================
# Train Model
# ==========================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# ==========================
# Prediction
# ==========================

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nAccuracy :", accuracy)

print("\nClassification Report\n")
print(classification_report(y_test, predictions))

# ==========================
# Save Model
# ==========================
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/churn_model.pkl")
joblib.dump(label_encoders, "model/label_encoders.pkl")

print("\nModel Saved Successfully!")