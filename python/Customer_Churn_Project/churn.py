import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score

# Load Dataset
df = pd.read_csv(r"C:\Users\DELL\Downloads\WA_Fn-UseC_-Telco-Customer-Churn.csv")

print(df.head())
print(df.info())
print(df.isnull().sum())

# Convert TotalCharges
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

# Drop customerID
df.drop("customerID", axis=1, inplace=True)

# Convert categorical columns into numeric
df = pd.get_dummies(df, drop_first=True)

print(df.dtypes)

# Features and Target
X = df.drop("Churn_Yes", axis=1)
y = df["Churn_Yes"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = LogisticRegression(max_iter=5000)
model.fit(X_train, y_train)

# Prediction
prediction = model.predict(X_test)

# Evaluation
print("Accuracy :", accuracy_score(y_test, prediction))
print("Recall :", recall_score(y_test, prediction))
print("ROC AUC :", roc_auc_score(y_test, prediction))
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(n_estimators=100, random_state=42)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

print("\nRandom Forest Results")
print("Accuracy :", accuracy_score(y_test, rf_pred))
print("Recall :", recall_score(y_test, rf_pred))
print("ROC AUC :", roc_auc_score(y_test, rf_pred))
importance = pd.Series(rf.feature_importances_, index=X.columns)
importance = importance.sort_values(ascending=False)

plt.figure(figsize=(10,5))
importance.head(10).plot(kind="bar")
plt.title("Top 10 Important Features")
plt.xlabel("Features")
plt.ylabel("Importance")
plt.tight_layout()
plt.show()
plt.figure(figsize=(5,5))
y.value_counts().plot(kind="pie", autopct="%1.1f%%")
plt.title("Customer Churn Distribution")
plt.ylabel("")
plt.show()