
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# Step 1: Load dataset
df = pd.read_csv("set3_loan_approval.csv")

# Step 2: Separate features and target
X = df.drop("loan_status", axis=1)
y = df["loan_status"]

# Step 3: Preprocessing
num_cols = X.select_dtypes(include=["number"]).columns
cat_cols = X.select_dtypes(exclude=["number"]).columns

preprocessor = ColumnTransformer([
    ("num", make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler()
    ), num_cols),

    ("cat", make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore")
    ), cat_cols)
])

# Step 4: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Step 5: Train models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(random_state=42)
}

best_model = None
best_f1 = -1

# Step 6: Evaluate models
for name, model in models.items():
    pipeline = make_pipeline(preprocessor, model)
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(
        y_test, predictions,
        pos_label="approved",
        zero_division=0
    )

    print(name)
    print("Accuracy:", accuracy)
    print("F1 Score:", f1)

    if f1 > best_f1:
        best_f1 = f1
        best_model = pipeline

# Step 7: Save best model
joblib.dump(best_model, "model.pkl")

print("Pipeline Execution Completed")
print("Best Model F1 Score:", best_f1)
