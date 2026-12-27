import streamlit as st
import pandas as pd
import joblib
# ---------------------------------------------------------
# CUSTOM UI STYLING
# ---------------------------------------------------------

st.markdown("""
<style>

    /* ---------- PAGE ---------- */

    .stApp {
        background: #f4f7fb;
    }

    .block-container {
        max-width: 1100px;
        padding-top: 2rem;
        padding-bottom: 4rem;
    }


    /* ---------- HERO ---------- */

    .hero {
        background: linear-gradient(
            135deg,
            #17324d 0%,
            #245b78 55%,
            #2f7184 100%
        );

        padding: 2.2rem 2.4rem;
        border-radius: 22px;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 30px rgba(23, 50, 77, 0.15);
    }

    .hero-title {
        color: white;
        font-size: 2.5rem;
        font-weight: 750;
        margin-bottom: 0.35rem;
        letter-spacing: -0.5px;
    }

    .hero-subtitle {
        color: #dcebf2;
        font-size: 1.05rem;
        line-height: 1.6;
        max-width: 800px;
    }

    .hero-badge {
        display: inline-block;
        background: rgba(255,255,255,0.13);
        color: white;
        border: 1px solid rgba(255,255,255,0.2);
        padding: 0.35rem 0.8rem;
        border-radius: 20px;
        font-size: 0.78rem;
        margin-top: 1rem;
        margin-right: 0.35rem;
    }


    /* ---------- INFO CARDS ---------- */

    .info-card {
        background: white;
        padding: 1.25rem 1.4rem;
        border-radius: 16px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 4px 15px rgba(15, 23, 42, 0.04);
        margin-bottom: 1rem;
    }

    .info-card-title {
        font-size: 1rem;
        font-weight: 700;
        color: #17324d;
        margin-bottom: 0.35rem;
    }

    .info-card-text {
        color: #64748b;
        font-size: 0.92rem;
        line-height: 1.55;
    }


    /* ---------- STAT CARDS ---------- */

    .stat-card {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 1.1rem;
        text-align: center;
        box-shadow: 0 4px 15px rgba(15, 23, 42, 0.04);
    }

    .stat-number {
        font-size: 1.55rem;
        font-weight: 750;
        color: #245b78;
    }

    .stat-label {
        font-size: 0.78rem;
        color: #64748b;
        margin-top: 0.2rem;
    }


    /* ---------- SECTION HEADINGS ---------- */

    .section-title {
        font-size: 1.4rem;
        font-weight: 700;
        color: #17324d;
        margin-top: 1.5rem;
        margin-bottom: 0.7rem;
    }

    .section-number {
        color: #2f7184;
        font-weight: 750;
    }


    /* ---------- QUESTION AREA ---------- */

    .question-intro {
        background: #eef6f8;
        border-left: 4px solid #2f7184;
        padding: 0.9rem 1rem;
        border-radius: 8px;
        color: #42606d;
        font-size: 0.9rem;
        margin-bottom: 1.2rem;
    }


    /* ---------- BUTTON ---------- */

    div.stButton > button {
        border-radius: 12px;
        height: 3.1rem;
        font-size: 1rem;
        font-weight: 650;
        border: none;
        box-shadow: 0 6px 16px rgba(36, 91, 120, 0.18);
    }


    /* ---------- RESULT ---------- */

    .result-card {
        background: white;
        padding: 1.8rem;
        border-radius: 20px;
        border: 1px solid #dce5ec;
        box-shadow: 0 8px 25px rgba(15, 23, 42, 0.06);
        margin-top: 1rem;
        text-align: center;
    }

    .result-icon {
        font-size: 2.5rem;
        margin-bottom: 0.4rem;
    }

    .result-title {
        font-size: 1.55rem;
        font-weight: 750;
        color: #17324d;
    }

    .result-description {
        color: #64748b;
        font-size: 0.92rem;
        margin-top: 0.45rem;
    }


    /* ---------- DISCLAIMER ---------- */

    .disclaimer {
        background: #fffaf0;
        border: 1px solid #ead9ad;
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        color: #705c2c;
        font-size: 0.87rem;
        line-height: 1.55;
        margin-top: 1.5rem;
    }


    /* ---------- STREAMLIT INPUTS ---------- */

    div[data-baseweb="select"] > div {
        border-radius: 10px;
    }

    div[data-testid="stNumberInput"] input {
        border-radius: 10px;
    }

    /* Remove excessive top spacing */

    h1, h2, h3 {
        color: #17324d;
    }

</style>
""", unsafe_allow_html=True)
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
# ---------------------------------------------------------
# HERO HEADER
# ---------------------------------------------------------

st.markdown(
    """
    <div class="hero">
        <div class="hero-title">
            🧠 ASD Screening System
        </div>
        <div class="hero-subtitle">
            Early Detection of Autism Spectrum Disorder
            Using Machine Learning
            <br>
            AI-assisted behavioral screening powered by a
            Support Vector Machine classification model.
        </div>
        <div>
            <span class="hero-badge">SVM Classification</span>
            <span class="hero-badge">Machine Learning</span>
            <span class="hero-badge">Behavioral Screening</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)



# ---------------------------------------------------------
# PROJECT HIGHLIGHTS
# ---------------------------------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="stat-card">
        <div class="stat-number">10</div>
        <div class="stat-label">Behavioral Features</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="stat-card">
        <div class="stat-number">90.22%</div>
        <div class="stat-label">SVM Accuracy</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="stat-card">
        <div class="stat-number">91.50%</div>
        <div class="stat-label">F1-Score</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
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
st.markdown(
    '<div class="section-title">1. Personal Information</div>',
    unsafe_allow_html=True
)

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
st.markdown(
    '<div class="section-title">2. Behavioral Screening</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="info-card">
    <div class="info-card-title">Behavioral assessment</div>
    <div class="info-card-text">
        Please answer each item based on the person's observed behavior.
        There are no right or wrong answers.
    </div>
</div>
""", unsafe_allow_html=True)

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

st.caption("10 behavioral screening items")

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

if st.button(
    "🔍  Run ASD Screening",
    use_container_width=True,
    type="primary"
):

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
    st.markdown(
        '<div class="section-title">3. Screening Result</div>', unsafe_allow_html=True
    )

    if prediction == 1:
        st.markdown("""
        <div class="result-card">
            <div class="result-title">
                ⚠️ Screening Result
            </div>
            <div class="confidence">
                ASD-related patterns detected in the submitted screening data
            </div>
        </div>
        """, unsafe_allow_html=True
        )

        st.metric(
            label="Model Confidence",
            value=f"{confidence:.2f}%"
        )

        st.info(
            "The SVM model identified patterns in the provided "
            "screening information that are associated with ASD "
            "screening data."
        )

    else:
        
        st.markdown("""
        <div class="result-card">
            <div class="result-title">
                ✅ Screening Result
            </div>
            <div class="confidence">
                No strong ASD-related pattern detected in the submitted screening data
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.metric(
            label="Model Confidence",
            value=f"{confidence:.2f}%"
        )

        st.info(
            "The SVM model did not identify strong patterns associated "
            "with ASD screening data."
        )
    st.markdown("""
    <div class="disclaimer">
        <strong>Important:</strong> This application is a machine-learning
        screening support tool and is not a medical diagnostic system.
        The result should not be considered a diagnosis. Professional
        clinical evaluation by a qualified healthcare professional is
        required for diagnosis and further assessment.
    </div>
    """, unsafe_allow_html=True
    )