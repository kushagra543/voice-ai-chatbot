VOICE_SUPPORTED = True
try:
    import speech_recognition as sr
    import sounddevice as sd
    import scipy.io.wavfile as wav
    import pyttsx3
except Exception:
    VOICE_SUPPORTED = False

import streamlit as st
import json
import pickle
import random
import re
import time
import numpy as np
import tempfile

from langdetect import detect

# ================= VOICE SAFE IMPORT =================
VOICE_SUPPORTED = True
try:
    import speech_recognition as sr
    import sounddevice as sd
    import scipy.io.wavfile as wav
    import pyttsx3
except Exception:
    VOICE_SUPPORTED = False

# ================= TEXT PREPROCESS =================
def clean_text(text):
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text.lower().strip()

# ================= LOAD ML MODEL =================
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))
model = pickle.load(open("model/chatbot_model.pkl", "rb"))

with open("data/intents.json", "r", encoding="utf-8") as f:
    intents = json.load(f)["intents"]

# ================= TEXT TO SPEECH =================
def speak(text, lang="en"):
    if not VOICE_SUPPORTED:
        return

    engine = pyttsx3.init()
    engine.setProperty("rate", 135)
    engine.setProperty("volume", 1.0)

    voices = engine.getProperty("voices")
    try:
        if lang == "hi" and len(voices) > 1:
            engine.setProperty("voice", voices[1].id)
        else:
            engine.setProperty("voice", voices[0].id)
    except:
        pass

    engine.say(text)
    engine.runAndWait()

# ================= LANGUAGE DETECTION =================
def detect_language(text):
    try:
        return "hi" if detect(text) == "hi" else "en"
    except:
        return "en"

# ================= VOICE INPUT =================
def get_voice_input():
    if not VOICE_SUPPORTED:
        return None

    fs = 44100
    duration = 5
    r = sr.Recognizer()

    with st.spinner("🎙️ Listening..."):
        recording = sd.rec(
            int(duration * fs),
            samplerate=fs,
            channels=1,
            dtype="float32"
        )
        sd.wait()

    recording = np.int16(
        recording / np.max(np.abs(recording)) * 32767
    )

    temp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    wav.write(temp_file.name, fs, recording)

    with sr.AudioFile(temp_file.name) as source:
        audio = r.record(source)

    try:
        return r.recognize_google(audio)
    except:
        return None

# ================= STREAMLIT UI =================
st.set_page_config(page_title="Voice AI Chatbot", page_icon="🤖")

# ---------- SIDEBAR ----------
st.sidebar.title("🤖 AI Chatbot Controls")

if VOICE_SUPPORTED:
    voice_mode = st.sidebar.checkbox("🔊 Enable Voice Reply", value=True)

    if st.sidebar.button("🎤 Speak"):
        voice_text = get_voice_input()
        if voice_text:
            st.session_state.voice_input = voice_text
else:
    st.sidebar.info("🔇 Voice disabled on cloud deployment")
    voice_mode = False

if st.sidebar.button("🧹 Clear Chat"):
    st.session_state.messages = []

# ---------- MAIN ----------
st.title("🤖 Voice AI Chatbot")
st.write("Smart • Bilingual • ML Powered")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "voice_input" not in st.session_state:
    st.session_state.voice_input = None

# Show chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ================= SINGLE INPUT =================
user_input = st.chat_input(
    "Type your message or use 🎤 voice...",
    key="chat_input_box"
)

# Voice input priority (once)
if st.session_state.voice_input:
    user_input = st.session_state.voice_input
    st.session_state.voice_input = None

# ================= CHAT LOGIC =================
if user_input:
    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.spinner("🤖 Bot is typing..."):
        time.sleep(0.6)

        cleaned = clean_text(user_input)
        user_lang = detect_language(user_input)

        greetings = [
            "hi", "hello", "hey", "hii", "helo",
            "namaste", "ram ram", "namaskar"
        ]

        # ✅ GREETING (STRICT)
        if cleaned in greetings and len(cleaned.split()) == 1:
            bot_response = random.choice([
                "Hello! How can I help you today?",
                "Namaste 🙏 Bataiye, main aapki kya madad kar sakta hoon?"
            ])

        # 🔥 HIGH PRIORITY INTENT SHORTCUTS
        elif "refund" in cleaned:
            bot_response = random.choice([
                "Sure. 😊 Your refund request has been registered.",
                "No problem. Your refund will be processed within five to seven working days."
            ])

        elif "order" in cleaned:
            bot_response = random.choice([
                "Please share your order ID so I can check the status.",
                "Sure. Can you provide your order number?"
            ])

        elif "contact" in cleaned or "support" in cleaned:
            bot_response = random.choice([
                "You can contact our support team at support@example.com.",
                "Our support team will reach out to you shortly."
            ])

        # 🤖 ML FALLBACK
        else:
            X = vectorizer.transform([cleaned])
            tag = model.predict(X)[0]
            confidence = model.predict_proba(X).max()

            if confidence < 0.05:
                bot_response = "Sorry, I did not understand. Could you please rephrase?"
            else:
                bot_response = "Sorry, I did not understand."
                for intent in intents:
                    if intent["tag"] == tag:
                        bot_response = random.choice(intent["responses"])
                        break

    st.session_state.messages.append(
        {"role": "assistant", "content": bot_response}
    )
    with st.chat_message("assistant"):
        st.markdown(bot_response)

    # 🔊 SAFE VOICE OUTPUT
    if voice_mode and VOICE_SUPPORTED:
        speak(bot_response, user_lang)
