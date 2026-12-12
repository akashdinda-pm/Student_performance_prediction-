import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# Load dataset
data = pd.read_csv("dataset/student_data.csv")

print("Dataset Loaded Successfully!")
print("Columns:", data.columns.tolist())

# Target column
target = "Exam Score"

X = data.drop(columns=[target])
y = data[target]

# Identify columns
categorical = X.select_dtypes(include=["object"]).columns.tolist()
numerical = X.select_dtypes(include=["number"]).columns.tolist()

# Preprocessing
preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numerical),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
])

# Create model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)

print("\nModel Training Successful!")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Save model and feature information
os.makedirs("model", exist_ok=True)

joblib.dump({
    "model": model,
    "features": list(X.columns),
    "defaults": X.iloc[0].to_dict()
}, "model/student_model.pkl")

print("\nStudent Model Saved Successfully!")
