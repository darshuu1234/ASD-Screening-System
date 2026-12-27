import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Load the cleaned dataset
input_file = "dataset/ASD_Behavioural_Cleaned.csv"
df = pd.read_csv(input_file)

print("Original dataset shape:", df.shape)

# Create a copy so the original dataframe remains unchanged
data = df.copy()

# Convert text columns into numerical values
label_encoder = LabelEncoder()

data["gender"] = label_encoder.fit_transform(data["gender"])
data["ethnicity"] = label_encoder.fit_transform(data["ethnicity"])
data["jaundice"] = label_encoder.fit_transform(data["jaundice"])

# Convert target label
data["ASD_label"] = data["ASD_label"].map({
    "YES": 1,
    "NO": 0
})

# Separate input features and target
X = data.drop("ASD_label", axis=1)
y = data["ASD_label"]

# Save the processed dataset
processed_data = pd.concat([X, y], axis=1)
output_file = "dataset/ASD_Behavioural_Processed.csv"
processed_data.to_csv(output_file, index=False)

print("Preprocessing completed successfully")
print("Processed dataset shape:", processed_data.shape)
print("Features:", list(X.columns))
print("Target values:")
print(y.value_counts())
