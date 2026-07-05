import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv("Dataset Heart Disease.csv")

# Remove unnecessary column
df = df.drop("Unnamed: 0", axis=1)

# Features and Target
X = df.drop("target", axis=1)
y = df["target"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "heart_model.pkl")

print("✅ Model trained successfully!")
print("✅ heart_model.pkl created.")