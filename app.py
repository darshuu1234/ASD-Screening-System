import streamlit as st
import pandas as pd
import joblib
import time
# ---------------------------------------------------------
# CUSTOM UI STYLING
# ---------------------------------------------------------


st.markdown("""
<style>
/* ---------- GLOBAL PAGE ---------- */
.stApp {
    background: linear-gradient(135deg, #f3f7fc 0%, #edf4f8 100%);
    color: #23364d;
}

.block-container {
    max-width: 1120px;
    padding-top: 1.8rem;
    padding-bottom: 3.5rem;
}

/* ---------- HERO HEADER ---------- */
.hero {
    background: linear-gradient(125deg, #10283f 0%, #174c65 55%, #168b91 100%);
    padding: 2.5rem;
    border-radius: 24px;
    margin-bottom: 1.6rem;
    box-shadow: 0 14px 35px rgba(16, 40, 63, 0.16);
    border: 1px solid rgba(255,255,255,0.12);
}

.hero-title {
    color: #ffffff;
    font-size: clamp(2rem, 4vw, 2.8rem);
    font-weight: 800;
    letter-spacing: -1px;
    line-height: 1.2;
    margin-bottom: 0.7rem;
}

.hero-subtitle {
    color: #e0f0f5;
    font-size: 1.02rem;
    line-height: 1.8;
    max-width: 760px;
}

.hero-badge {
    display: inline-block;
    background: rgba(255,255,255,0.12);
    color: #ffffff;
    border: 1px solid rgba(255,255,255,0.22);
    padding: 0.4rem 0.8rem;
    border-radius: 30px;
    font-size: 0.78rem;
    margin-top: 1rem;
    margin-right: 0.35rem;
}

/* ---------- CARDS ---------- */
.info-card,
.stat-card,
.result-card {
    background: rgba(255,255,255,0.96);
    border: 1px solid #dce7ef;
    box-shadow: 0 8px 24px rgba(27, 57, 81, 0.055);
    transition: box-shadow 0.2s ease, transform 0.2s ease;
}

.info-card {
    padding: 1.35rem 1.5rem;
    border-radius: 18px;
    margin-bottom: 1rem;
}

.info-card-title {
    font-size: 1.03rem;
    font-weight: 750;
    color: #173b56;
    margin-bottom: 0.4rem;
}

.info-card-text {
    color: #61758a;
    font-size: 0.93rem;
    line-height: 1.7;
}

.stat-card {
    border-radius: 18px;
    padding: 1.35rem 0.8rem;
    text-align: center;
}

.stat-number {
    font-size: 1.8rem;
    font-weight: 800;
    color: #147f88;
    letter-spacing: -0.5px;
}

.stat-label {
    font-size: 0.8rem;
    color: #63788b;
    margin-top: 0.35rem;
}

/* ---------- SECTION HEADINGS ---------- */
.section-title {
    font-size: 1.4rem;
    font-weight: 800;
    color: #173b56;
    margin-top: 1.5rem;
    margin-bottom: 0.85rem;
}

.section-number {
    color: #168b91;
    font-weight: 800;
}

h1, h2, h3 {
    color: #173b56;
}

/* ---------- QUESTION INTRO ---------- */
.question-intro {
    background: #e8f5f5;
    border-left: 4px solid #168b91;
    padding: 1rem 1.1rem;
    border-radius: 10px;
    color: #365d69;
    font-size: 0.92rem;
    line-height: 1.65;
    margin-bottom: 1.2rem;
}

/* ---------- INPUTS ---------- */
div[data-baseweb="select"] > div {
    border-radius: 12px !important;
    border-color: #d5e1eb !important;
    background: #ffffff !important;
    background-color: #ffffff !important;
}

div[data-testid="stNumberInput"] input {
    border-radius: 12px;
    background: #ffffff;
}

div[data-testid="stSelectbox"] label,
div[data-testid="stNumberInput"] label {
    color: #29465d;
    font-weight: 600;
}

/* ---------- BUTTONS ---------- */
div.stButton > button {
    border-radius: 12px;
    min-height: 2.9rem;
    font-size: 0.94rem;
    font-weight: 650;
    border: 1px solid #d8e5ed;
    transition: all 0.2s ease;
}

div.stButton > button[kind="primary"] {
    background: linear-gradient(110deg, #17677b, #168b91);
    color: #ffffff;
    border: none;
    box-shadow: 0 7px 18px rgba(22, 139, 145, 0.2);
}

div.stButton > button:hover {
    border-color: #168b91;
    transform: translateY(-1px);
}

/* ---------- SCREENING RESULT ---------- */
.result-card {
    padding: 2rem 1.5rem;
    border-radius: 22px;
    margin-top: 1rem;
    text-align: center;
}

.result-title {
    font-size: 1.5rem;
    font-weight: 800;
    color: #173b56;
}

.confidence {
    color: #526b7e;
    font-size: 0.96rem;
    line-height: 1.65;
    margin-top: 0.6rem;
}

/* ---------- DISCLAIMER ---------- */
.disclaimer {
    background: #fff9ed;
    border: 1px solid #efdfba;
    border-radius: 15px;
    padding: 1.15rem 1.3rem;
    color: #705a2c;
    font-size: 0.88rem;
    line-height: 1.7;
    margin-top: 1.5rem;
}

/* ---------- CHAT ---------- */
div[data-testid="stChatMessage"] {
    border: 1px solid #e0eaf0;
    border-radius: 16px;
    padding: 0.8rem 1rem;
    background: rgba(255,255,255,0.8);
}

div[data-testid="stChatInput"] {
    border-radius: 15px;
}

/* ---------- DIVIDERS ---------- */
hr {
    border-color: #dce7ef;
}

/* ---------- MOBILE ---------- */
@media (max-width: 640px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }

    .hero {
        padding: 1.5rem;
        border-radius: 18px;
    }

    .hero-title {
        font-size: 2rem;
    }

    .stat-number {
        font-size: 1.35rem;
    }
}

/* ---------- POLISHED SCREENING CARDS ---------- */
div[data-testid="stVerticalBlockBorderWrapper"] {
    border: 1px solid #9fc5e0;
    border-radius: 16px;
    background: rgba(255, 255, 255, 0.88);
    box-shadow: 0 5px 16px rgba(23, 59, 86, 0.045);
}

/* Give cards comfortable internal spacing */
div[data-testid="stVerticalBlockBorderWrapper"] > div {
    padding: 0.65rem;
}

/* Keep answer controls visually consistent */
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    border-radius: 10px !important;
    background: #ffffff !important;
    background-color: #ffffff !important;
}

/* Improve the question text */
div[data-testid="stVerticalBlockBorderWrapper"] p {
    color: #173b56;
    line-height: 1.55;
}
```css
/* ---------- GEMINI ASSISTANT ---------- */
.assistant-intro {
    background: linear-gradient(135deg, #e8f7f5, #edf5fc);
    border: 1px solid #d3e9e9;
    border-radius: 18px;
    padding: 1.2rem 1.4rem;
    margin: 0.7rem 0 1.2rem 0;
}

.assistant-title {
    color: #173b56;
    font-size: 1.45rem;
    font-weight: 800;
    margin-bottom: 0.35rem;
}

.assistant-description {
    color: #5c7185;
    font-size: 0.92rem;
    line-height: 1.65;
}

.assistant-label {
    color: #173b56;
    font-size: 1rem;
    font-weight: 750;
    margin-bottom: 0.7rem;
}

div[data-testid="stChatMessage"] {
    background: #ffffff;
    border: 1px solid #dce8ef;
    border-radius: 16px;
    padding: 1rem;
    margin-bottom: 0.8rem;
}

div[data-testid="stChatInput"] {
    border: 1px solid #cbdfe8;
    border-radius: 15px;
    background: #ffffff;
}

div[data-testid="stChatInput"] textarea {
    font-size: 0.95rem;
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

st.markdown("""
<div class="info-card">
    <div class="info-card-title">Basic information</div>
    <div class="info-card-text">
        Enter the person's details before starting the behavioral screening.
    </div>
</div>
""", unsafe_allow_html=True)

col_age, col_gender, col_ethnicity, col_jaundice = st.columns(4)

with col_age:
    age = st.number_input(
        "Age",
        min_value=1,
        max_value=100,
        value=18,
        step=1
    )

with col_gender:
    gender = st.selectbox(
        "Gender",
        options=sorted(cleaned_data["gender"].unique())
    )

with col_ethnicity:
    ethnicity = st.selectbox(
        "Ethnicity",
        options=sorted(cleaned_data["ethnicity"].unique())
    )

with col_jaundice:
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


# Display the 10 questions in two columns

# Display screening questions in two columns

question_items = list(questions.items())
left_col, right_col = st.columns(2)

for index, (feature, question) in enumerate(question_items):
    target_col = left_col if index < 5 else right_col

    with target_col:
        with st.container(border=True):
            st.markdown(
                f"**{index + 1}. {question}**"
            )

            answer = st.radio(
                "Answer",
                options=["No", "Yes"],
                key=feature,
                horizontal=True,
                label_visibility="collapsed"
            )

            answers[feature] = 1 if answer == "Yes" else 0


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
        '<div class="section-title">3. Screening Result</div>',
        unsafe_allow_html=True
    )

    if prediction == 1:
        result_icon = "⚠️"
        result_title = "ASD-related patterns detected"
        result_description = (
            "The model identified patterns associated with ASD "
            "screening data."
        )
        result_color = "#FFF4E5"
        result_border = "#F0D19A"
    else:
        result_icon = "✓"
        result_title = "No strong ASD-related pattern detected"
        result_description = (
            "The model did not identify strong patterns associated "
            "with ASD screening data."
        )
        result_color = "#EAF7F0"
        result_border = "#B8E3CC"

    # Compact result banner
    st.markdown(
        f"""
        <div style="
            background: {result_color};
            border: 1px solid {result_border};
            border-radius: 16px;
            padding: 1.15rem 1.4rem;
            margin: 0.5rem 0 1rem 0;
        ">
            <div style="
                display: flex;
                align-items: center;
                gap: 0.9rem;
            ">
                <div style="font-size: 1.8rem;">{result_icon}</div>
                <div>
                    <div style="
                        font-size: 1.2rem;
                        font-weight: 750;
                        color: #173B56;
                    ">{result_title}</div>
                    <div style="
                        color: #526B7E;
                        font-size: 0.92rem;
                        line-height: 1.5;
                        margin-top: 0.25rem;
                    ">{result_description}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Balanced information cards
    metric_col, explanation_col = st.columns([1, 1.5])

   
    with metric_col:
        st.markdown(
            f"""
            <div class="info-card" style="
                min-height: 140px;
                display: flex;
                flex-direction: column;
                justify-content: center;
                margin-bottom: 0;
            ">
                <div class="info-card-title">Model Confidence</div>
                <div style="
                    font-size: 2.2rem;
                    font-weight: 800;
                    color: #147F88;
                    margin-top: 0.6rem;
                ">{confidence:.2f}%</div>
                <div class="info-card-text">Confidence in the predicted class</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with explanation_col:
        st.markdown("""
        <div class="info-card">
            <div class="info-card-title">How to interpret this result</div>
            <div class="info-card-text">
                This percentage represents the model's confidence in its
                predicted class. It is not the probability that a person
                has or does not have autism.
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Medical disclaimer
    st.markdown("""
    <div class="disclaimer">
        <strong>Important:</strong> This application supports screening
        only and is not a medical diagnostic system. Its result cannot
        confirm or rule out autism. A qualified healthcare professional
        can advise whether further assessment is appropriate.
    </div>
    """, unsafe_allow_html=True)

# -----------------------------
# Gemini AI Assistant
# -----------------------------

st.divider()

st.markdown("""
<div class="assistant-intro">
    <div class="assistant-title">
        💬 ASD Information Assistant
    </div>
    <div class="assistant-description">
        Your AI-powered guide to autism information, screening,
        and helpful next steps. Ask questions in everyday language.
        This assistant provides educational information, not diagnoses.
    </div>
</div>
""", unsafe_allow_html=True)


if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

# Display previous messages
for message in st.session_state.chat_messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Suggested questions
st.markdown("**💡 Suggested questions**")

suggested_questions = [
    "What is autism?",
    "How common is ASD?",
    "What happens after a screening?",
    "How is ASD professionally diagnosed?"
]

col1, col2 = st.columns(2)

with col1:
    if st.button("📘 What is autism?", use_container_width=True):
        st.session_state.pending_question = suggested_questions[0]

    if st.button("🧭 What happens after a screening?", use_container_width=True):
        st.session_state.pending_question = suggested_questions[2]

with col2:
    if st.button("📊 How common is ASD?", use_container_width=True):
        st.session_state.pending_question = suggested_questions[1]

    if st.button("🩺 How is ASD professionally diagnosed?", use_container_width=True):
        st.session_state.pending_question = suggested_questions[3]

typed_question = st.chat_input("Ask a question about ASD...")

user_question = typed_question

if st.session_state.pending_question:
    user_question = st.session_state.pending_question
    st.session_state.pending_question = None


if user_question:

    st.session_state.chat_messages.append({
        "role": "user",
        "content": user_question
    })

    with st.chat_message("user"):
        st.markdown(user_question)

    ASD_SYSTEM_PROMPT = """
    You are an ASD Information Assistant.

    Provide reliable educational information about Autism Spectrum
    Disorder in simple, understandable language.

    Topics include:
    - ASD characteristics and symptoms
    - Communication and social interaction
    - Sensory sensitivities
    - Screening and professional assessment
    - Available support and therapies
    - Autism awareness and misconceptions

    Important rules:
    - Never diagnose autism.
    - Never interpret an SVM prediction as a diagnosis.
    - Never claim that a screening result confirms or rules out ASD.
    - Use respectful, non-judgmental language.
    - Do not invent medical facts or statistics.
    - Recommend qualified healthcare professionals for individual
      medical concerns.
    - If unsure, clearly say so.

    Keep answers around 100-150 words.
    Use simple language and bullet points where useful.
    """

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=st.secrets["GEMINI_API_KEY"],
            http_options=types.HttpOptions(timeout=45000)
        )

        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                start_time = time.time()
                answer = None

                for attempt in range(3):

                    try:
                        response = client.models.generate_content(
                            model="gemini-3.8-flash",
                            config={
                                "system_instruction": ASD_SYSTEM_PROMPT,
                                "temperature": 0.3,
                                "max_output_tokens": 1024,
                                "thinking_config": {
                                    "thinking_level": "low"
                                }
                            },
                            contents=user_question
                        )

                        answer = response.text

                        if not answer:
                            answer = "Sorry, I couldn't generate a response. Please try again."

                        break

                    except Exception as e:

                        error_message = str(e)

                        if "503" in error_message or "UNAVAILABLE" in error_message:

                            if attempt < 2:
                                time.sleep(2 ** (attempt + 1))
                            else:
                                answer = (
                                    "Gemini is temporarily experiencing "
                                    "high demand. Please try again shortly."
                                )
                        else:
                            raise

                st.caption(
                    f"Gemini response time: "
                    f"{time.time() - start_time:.2f} seconds"
                )

                st.markdown(answer)

        st.session_state.chat_messages.append({
            "role": "assistant",
            "content": answer
        })

    except Exception as e:

        st.error(
            f"Gemini error: {type(e).__name__}: {e}"
        )

