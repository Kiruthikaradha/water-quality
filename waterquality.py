import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
# Load dataset
df = pd.read_csv("D:/water quality/water_potability.csv")

# Preview data
print(df.head())
# Handle missing values
df = df.dropna()

# Features (X) and Target (y)
X = df.drop("Potability", axis=1)   # Potability = 0 (Not Safe), 1 (Safe)
y = df["Potability"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Decision Tree Classifier
model = DecisionTreeClassifier()
model.fit(X_train, y_train)


