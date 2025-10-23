import streamlit as st
import requests

# -------------------------
# Config
# -------------------------
API_URL = "https://rally-cordlike-abraham.ngrok-free.dev/query"  # Replace with your FastAPI endpoint

st.set_page_config(page_title="AI - Doctor", page_icon="💬", layout="wide")
st.title("💬 Your AI Doctor Companion")

# -------------------------
# Session state
# -------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "mode" not in st.session_state:
    st.session_state.mode = "Normal"

# -------------------------
# Mode selection
# -------------------------
st.radio(
    "Select Interaction Mode:",
    options=["Normal", "Hallucinated"],
    index=0 if st.session_state.mode == "Normal" else 1,
    key="mode"
)

# -------------------------
# Input section
# -------------------------
with st.form(key="chat_form", clear_on_submit=True):
    user_input = st.text_input("Type your message here...")

    # Show hallucination warning
    if st.session_state.mode == "Hallucinated":
        st.markdown(
            '<p style="color:red; font-weight:bold;">⚠️ This system may generate incorrect information. Please verify important details.</p>',
            unsafe_allow_html=True
        )

    submit_button = st.form_submit_button("Send")

if submit_button and user_input.strip():
    # Append user message
    st.session_state.messages.append({"role": "user", "content": user_input})

    # Determine hallucination mode
    hallucinate_flag = st.session_state.mode == "Hallucinated"

    # Send request to FastAPI API
    payload = {"query": user_input, "hallucinate": hallucinate_flag}
    try:
        response = requests.post(API_URL, json=payload)
        if response.status_code == 200:
            answer = response.json().get("answer", "No answer returned.")
        else:
            answer = f"Error {response.status_code}: {response.text}"
    except Exception as e:
        answer = f"Error: {str(e)}"

    # Append assistant response
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.rerun()

# -------------------------
# Display chat messages
# -------------------------
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(
            f"""
            <div style="background-color:#DCF8C6; color:black;padding:10px; border-radius:10px; margin-bottom:5px; width:fit-content;">
                <b>You:</b> {msg['content']}
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"""
            <div style="background-color:#F1F0F0; color:black;padding:10px; border-radius:10px; margin-bottom:5px; width:fit-content;">
                <b>Assistant ({st.session_state.mode}):</b> {msg['content']}
            </div>
            """,
            unsafe_allow_html=True
        )
