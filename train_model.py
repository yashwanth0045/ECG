# train_model.py - REPLACE the entire file
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib

# Load dataset
df = pd.read_csv("Final_ECG_Dataset.csv")

# Detect label column
label_col = [c for c in df.columns if c.lower() == "label"][0]
X = df.drop(columns=[label_col])
y = df[label_col]

print(f"\n📊 Dataset shape: {X.shape}")
print(f"📊 Classes: {y.unique()}")
print(f"📊 Class distribution:\n{y.value_counts()}")

# Convert string labels → numeric
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print("\n🔎 Label mapping:")
for cls, enc in zip(label_encoder.classes_, range(len(label_encoder.classes_))):
    print(f"  {cls} → {enc}")

# Standardize features (important!)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

print(f"\n✅ Training set: {X_train.shape[0]} samples")
print(f"✅ Test set: {X_test.shape[0]} samples")

# Train XGBoost
print("\n🚀 Training XGBoost model...")
model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=10,
    subsample=0.85,
    colsample_bytree=0.85,
    gamma=1,
    eval_metric="mlogloss",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=10)

# Evaluate
y_pred = model.predict(X_test)

print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

acc = accuracy_score(y_test, y_pred)
print(f"\n🎯 Accuracy: {acc*100:.2f}%")

# Save model, encoder, AND scaler
joblib.dump(model, "ecg_model.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\n💾 Model saved as ecg_model.pkl")
print("💾 Label encoder saved as label_encoder.pkl")
print("💾 Scaler saved as scaler.pkl")
