
import streamlit as st
from google import genai

st.set_page_config(page_title="Gemini Connection Test")
st.title("🧠 ASD Behavioral Assistant")
st.write("Testing the Gemini AI connection...")

try:
    api_key = st.secrets["GEMINI_API_KEY"]
    client = genai.Client(api_key=api_key)

    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents="Reply with one short sentence confirming that the AI assistant is connected."
    )

    st.success("Gemini connection successful!")
    st.write(response.text or "The model returned an empty response.")

except Exception as e:
    st.error("Gemini connection test failed.")
    st.write(f"{type(e).__name__}: {e}")
