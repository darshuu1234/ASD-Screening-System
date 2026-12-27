import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

# Load processed dataset
data = pd.read_csv("dataset/ASD_Behavioural_Processed.csv")

# Separate features and target
X = data.drop("ASD_label", axis=1)
y = data["ASD_label"]

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Total records:", len(data))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Feature scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Feature selection
selector = SelectKBest(score_func=f_classif, k=10)

X_train_selected = selector.fit_transform(X_train_scaled, y_train)
X_test_selected = selector.transform(X_test_scaled)

print("Feature selection completed successfully")
print("Selected features:", list(X.columns[selector.get_support()]))
# Create SVM classifier
# Create SVM classifier
base_svm = SVC(
    kernel="rbf",
    C=1.0,
    gamma="scale"
)

# Calibrate SVM probabilities
svm_model = CalibratedClassifierCV(
    base_svm,
    ensemble=False
)

print("SVM model created successfully")
# Train the SVM model
svm_model.fit(X_train_selected, y_train)

# Train the SVM model
svm_model.fit(X_train_selected, y_train)

print("SVM model training completed successfully")

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Make predictions on test data
y_pred = svm_model.predict(X_test_selected)

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n--- SVM Model Evaluation ---")
print("Accuracy :", round(accuracy * 100, 2), "%")
print("Precision:", round(precision * 100, 2), "%")
print("Recall   :", round(recall * 100, 2), "%")
print("F1-Score :", round(f1 * 100, 2), "%")
# Plot model performance metrics
metrics = {
    "Accuracy": accuracy * 100,
    "Precision": precision * 100,
    "Recall": recall * 100,
    "F1-Score": f1 * 100
}

plt.figure(figsize=(8, 5))
plt.bar(metrics.keys(), metrics.values())
plt.title("SVM Model Performance")
plt.xlabel("Evaluation Metrics")
plt.ylabel("Percentage")
plt.ylim(0, 100)

for i, value in enumerate(metrics.values()):
    plt.text(i, value + 1, f"{value:.2f}%", ha="center")

plt.tight_layout()

# Save performance graph
plt.savefig("models/model_performance.png")
plt.close()

print("Model performance graph saved successfully")

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)
# Plot confusion matrix
plt.figure(figsize=(6, 5))

plt.imshow(cm)
plt.title("SVM Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.xticks([0, 1], ["No ASD", "ASD"])
plt.yticks([0, 1], ["No ASD", "ASD"])

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.tight_layout()

# Save the confusion matrix graph
plt.savefig("models/confusion_matrix.png")
plt.close()

print("Confusion matrix graph saved successfully")

# Create models folder if it does not exist
os.makedirs("models", exist_ok=True)

# Save the trained SVM model
joblib.dump(svm_model, "models/svm_model.pkl")

# Save the feature scaler
joblib.dump(scaler, "models/scaler.pkl")

print("\nModel and scaler saved successfully")

# ---------------------------------------------------------
# MODEL COMPARISON
# ---------------------------------------------------------

print("\n--- Model Comparison ---")

# Create different machine learning models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "SVM": SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale"
    )
}

comparison_results = []

# Train and evaluate each model
for name, model in models.items():

    model.fit(X_train_selected, y_train)

    predictions = model.predict(X_test_selected)

    model_accuracy = accuracy_score(y_test, predictions)
    model_precision = precision_score(y_test, predictions)
    model_recall = recall_score(y_test, predictions)
    model_f1 = f1_score(y_test, predictions)

    comparison_results.append({
        "Model": name,
        "Accuracy": model_accuracy * 100,
        "Precision": model_precision * 100,
        "Recall": model_recall * 100,
        "F1-Score": model_f1 * 100
    })

    print(f"\n{name}")
    print("Accuracy :", round(model_accuracy * 100, 2), "%")
    print("Precision:", round(model_precision * 100, 2), "%")
    print("Recall   :", round(model_recall * 100, 2), "%")
    print("F1-Score :", round(model_f1 * 100, 2), "%")


# Convert results into a DataFrame
comparison_df = pd.DataFrame(comparison_results)

print("\n--- Complete Model Comparison ---")
print(comparison_df.to_string(index=False))


# Save comparison results
comparison_df.to_csv(
    "models/model_comparison.csv",
    index=False
)

print("\nModel comparison results saved successfully")
# Create model comparison graph

comparison_metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]

plt.figure(figsize=(10, 6))

x = range(len(comparison_df["Model"]))

width = 0.2

for i, metric in enumerate(comparison_metrics):
    values = comparison_df[metric]

    positions = [pos + (i - 1.5) * width for pos in x]

    plt.bar(
        positions,
        values,
        width=width,
        label=metric
    )

plt.xticks(
    list(x),
    comparison_df["Model"]
)

plt.ylabel("Percentage")
plt.xlabel("Machine Learning Models")
plt.title("Machine Learning Model Comparison")
plt.ylim(0, 100)

plt.legend()
plt.tight_layout()

plt.savefig("models/model_comparison.png")
plt.close()

print("Model comparison graph saved successfully")
