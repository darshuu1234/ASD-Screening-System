import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="ASD Screening System",
    page_icon="🧠",
    layout="centered"
)

# -----------------------------
# Title
# -----------------------------
st.title("🧠 Early Detection of Autism Spectrum Disorder")
st.subheader("Machine Learning Based ASD Screening System")

st.write(
    "This system uses a Support Vector Machine (SVM) model "
    "to provide an ASD screening prediction based on behavioral "
    "and demographic information."
)

st.divider()

# -----------------------------
# Load Model and Scaler
# -----------------------------
model = joblib.load("models/svm_model.pkl")
scaler = joblib.load("models/scaler.pkl")
# Create the same feature selector used during model training
selector = SelectKBest(score_func=f_classif, k=10)
# Fit selector using the same processed dataset used for training
processed_data = pd.read_csv(
    "dataset/ASD_Behavioural_Processed.csv"
)

X_processed = processed_data.drop("ASD_label", axis=1)
y_processed = processed_data["ASD_label"]

X_processed_scaled = scaler.transform(X_processed)

selector.fit(X_processed_scaled, y_processed)
# Load cleaned dataset for encoding
cleaned_data = pd.read_csv(
    "dataset/ASD_Behavioural_Cleaned.csv"
)

# -----------------------------
# Create Label Encoders
# -----------------------------
gender_encoder = LabelEncoder()
gender_encoder.fit(cleaned_data["gender"].astype(str))

ethnicity_encoder = LabelEncoder()
ethnicity_encoder.fit(cleaned_data["ethnicity"].astype(str))

jaundice_encoder = LabelEncoder()
jaundice_encoder.fit(cleaned_data["jaundice"].astype(str))

# -----------------------------
# Patient Information
# -----------------------------
st.header("1. Personal Information")

age = st.number_input(
    "Age",
    min_value=1,
    max_value=100,
    value=18,
    step=1
)

gender = st.selectbox(
    "Gender",
    options=sorted(cleaned_data["gender"].unique())
)

ethnicity = st.selectbox(
    "Ethnicity",
    options=sorted(cleaned_data["ethnicity"].unique())
)

jaundice = st.selectbox(
    "History of Jaundice",
    options=sorted(cleaned_data["jaundice"].unique())
)

# -----------------------------
# Behavioral Questions
# -----------------------------
st.header("2. Behavioral Screening Questions")

st.write(
    "Please answer each question based on the person's behavior."
)

questions = {
    "A1": "Does the person have difficulty maintaining eye contact?",
    "A2": "Does the person have difficulty responding to social interaction?",
    "A3": "Does the person have difficulty showing interest in others?",
    "A4": "Does the person have difficulty communicating with others?",
    "A5": "Does the person have difficulty adapting to changes?",
    "A6": "Does the person show unusual repetitive behavior?",
    "A7": "Does the person have difficulty with social relationships?",
    "A8": "Does the person show unusual behavior or movements?",
    "A9": "Does the person have difficulty understanding social situations?",
    "A10": "Does the person show difficulty with communication or interaction?"
}

answers = {}

for feature, question in questions.items():
    answer = st.selectbox(
        question,
        options=["No", "Yes"],
        key=feature
    )

    if answer == "Yes":
        answers[feature] = 1
    else:
        answers[feature] = 0

# -----------------------------
# Prediction Button
# -----------------------------
st.divider()

if st.button("🔍 Predict ASD Screening Result", use_container_width=True):

    # Encode demographic values
    gender_encoded = gender_encoder.transform([gender])[0]
    ethnicity_encoded = ethnicity_encoder.transform([ethnicity])[0]
    jaundice_encoded = jaundice_encoder.transform([jaundice])[0]

    # Create input data in the EXACT same order
    # used during SVM model training
    input_data = pd.DataFrame([{
        "A1": answers["A1"],
        "A2": answers["A2"],
        "A3": answers["A3"],
        "A4": answers["A4"],
        "A5": answers["A5"],
        "A6": answers["A6"],
        "A7": answers["A7"],
        "A8": answers["A8"],
        "A9": answers["A9"],
        "A10": answers["A10"],
        "Age": age,
        "gender": gender_encoded,
        "ethnicity": ethnicity_encoded,
        "jaundice": jaundice_encoded
    }])

    # Scale input using the same scaler
    # Scale input using the same scaler
    input_scaled = scaler.transform(input_data)

    # Apply feature selection
    input_selected = selector.transform(input_scaled)

    # Make prediction
    prediction = model.predict(input_selected)[0]
    # Make prediction
    prediction_probability = model.predict_proba(input_selected)[0]
    confidence = prediction_probability[prediction] * 100

    st.divider()

    # -----------------------------
    # Display Result
    # -----------------------------
    st.header("3. Screening Result")

    if prediction == 1:
        st.error(
            "⚠️ Screening Prediction: ASD indication detected"
        )

        st.write(
            f"Model confidence: **{confidence:.2f}%**"
        )

        st.write(
            "The model has identified patterns in the provided "
            "information that are associated with ASD screening data."
        )

    else:
        st.success(
            "✅ Screening Prediction: No ASD indication detected"
        )

        st.write(
            f"Model confidence: **{confidence:.2f}%**"
        )

        st.write(
            "The model did not identify patterns strongly associated "
            "with ASD screening data."
        )
    st.warning(
        "Important: This system is a machine-learning screening "
        "support tool and does not provide a medical diagnosis. "
        "Professional clinical evaluation is required for diagnosis."
    )