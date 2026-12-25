"""Web demo: streamlit run app.py"""
from pathlib import Path

import streamlit as st

from ser.predict import load_model, predict

st.title("Speech Emotion Recognition")
if not Path("outputs/model.pt").exists():
    st.error("Train the model first: python -m ser.train --data data")
    st.stop()

model, ck = st.cache_resource(load_model)()
file = st.file_uploader("Upload a WAV file", type="wav")
recording = st.audio_input("Or record your voice")
audio = file or recording
if audio:
    st.audio(audio)
    audio.seek(0)
    probs = predict(audio, model, ck)
    top = max(probs, key=probs.get)
    st.subheader(f"{top.title()} ({probs[top]:.0%})")
    st.bar_chart(probs)
