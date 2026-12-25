"""Web demo: streamlit run app.py"""
import hashlib
import json
from collections import Counter
from pathlib import Path

import streamlit as st

from ser.config import SAMPLE_RATE
from ser.features import load_audio
from ser.predict import load_model, predict

EMOJI = {"neutral": "😐", "happy": "😊", "sad": "😢", "angry": "😠",
         "fearful": "😨", "disgust": "🤢", "surprised": "😲"}

st.set_page_config(page_title="Speech Emotion AI", page_icon="🎙️", layout="centered")

bars = "".join(f"<i style='animation-delay:{i * 0.09:.2f}s'></i>" for i in range(24))
floating = "".join(
    f"<img src='https://skillicons.dev/icons?i={name}' alt='' "
    f"style='left:{5 + i * 16}%; animation-duration:{16 + i % 3 * 5}s; "
    f"animation-delay:-{i * 4}s'>"
    for i, name in enumerate(["py", "pytorch", "sklearn", "git", "github", "githubactions"]))

st.markdown(f"""
<style>
.stApp {{background:linear-gradient(135deg,#0f0c29,#302b63,#4a1747,#0b3a53,#0f0c29);
  background-size:400% 400%; animation:flow 18s ease infinite;}}
[data-testid="stHeader"] {{background:transparent;}}
.float {{position:fixed; inset:0; overflow:hidden; pointer-events:none; z-index:0;}}
.float img {{position:absolute; bottom:-60px; width:46px; opacity:0;
  animation:rise linear infinite;}}
[data-testid="stMetric"] {{background:rgba(255,255,255,.08); border-radius:16px; padding:14px;
  border:1px solid rgba(255,255,255,.18); backdrop-filter:blur(8px);
  transition:transform .25s;}}
[data-testid="stMetric"]:hover {{transform:translateY(-6px);}}
@keyframes rise {{0% {{transform:translateY(0) rotate(0); opacity:0}}
  10%,85% {{opacity:.35}} 100% {{transform:translateY(-110vh) rotate(360deg); opacity:0}}}}
.hero {{text-align:center; padding:28px 16px; border-radius:20px; color:white;
  background:linear-gradient(120deg,#6a11cb,#2575fc,#ff4b8b,#6a11cb);
  background-size:300% 300%; animation:flow 9s ease infinite;}}
.hero h1 {{color:white; margin:0; padding:0;}}
.eq {{display:flex; justify-content:center; align-items:center; gap:5px; height:60px;}}
.eq i {{width:6px; height:12px; border-radius:4px; background:white;
  animation:beat 1s ease-in-out infinite;}}
.result {{text-align:center; font-size:72px; animation:pop .6s ease;}}
.icons {{text-align:center; margin:14px 0;}}
@keyframes flow {{0%,100% {{background-position:0 50%}} 50% {{background-position:100% 50%}}}}
@keyframes beat {{0%,100% {{height:12px}} 50% {{height:52px}}}}
@keyframes pop {{from {{transform:scale(.3); opacity:0}} to {{transform:scale(1); opacity:1}}}}
@media (prefers-reduced-motion: reduce) {{.stApp, .hero, .eq i, .result, .float img {{animation:none}}}}
</style>
<div class="float">{floating}</div>
<div class="hero"><h1>🎙️ Speech Emotion AI</h1>
<p>Upload or record English speech and see the predicted emotion</p>
<div class="eq">{bars}</div></div>
<div class="icons"><img src="https://skillicons.dev/icons?i=py,pytorch,sklearn,github,githubactions"
 alt="Python, PyTorch, Scikit-learn, GitHub, GitHub Actions" style="max-width:100%"></div>
""", unsafe_allow_html=True)

if not Path("outputs/model.pt").exists():
    st.error("Train the model first: python -m ser.train --data data")
    st.stop()

metrics_file = Path("outputs/metrics.json")
if metrics_file.exists():
    m = json.loads(metrics_file.read_text())
    st.subheader("📊 Model statistics")
    a, b, c = st.columns(3)
    a.metric("Test accuracy", f"{m['accuracy']:.0%}")
    b.metric("Macro-F1", f"{m['macro_f1']:.2f}")
    c.metric("UAR", f"{m['uar']:.2f}")

history = st.session_state.setdefault("history", {})

model, ck = st.cache_resource(load_model)()
upload_tab, record_tab = st.tabs(["📁 Upload", "🎤 Record"])
file = upload_tab.file_uploader("Upload a WAV file", type="wav")
recording = record_tab.audio_input("Record your voice")
audio = file or recording

if audio:
    data = audio.getvalue()
    st.audio(data)
    audio.seek(0)
    with st.spinner("Listening..."):
        probs = predict(audio, model, ck)
    top = max(probs, key=probs.get)
    history[hashlib.md5(data).hexdigest()] = (top, probs[top])

    st.markdown(f"<div class='result'>{EMOJI[top]}</div>", unsafe_allow_html=True)
    st.markdown(f"<h2 style='text-align:center'>{top.title()} · {probs[top]:.0%}</h2>",
                unsafe_allow_html=True)
    for emotion, p in sorted(probs.items(), key=lambda kv: -kv[1]):
        st.progress(p, text=f"{EMOJI[emotion]} {emotion.title()} {p:.0%}")
    audio.seek(0)
    st.caption("Waveform (silence trimmed, first 3 seconds)")
    st.line_chart(load_audio(audio)[::80], height=160)
    st.caption(f"Model input: {SAMPLE_RATE // 1000} kHz mono")

if history:
    st.subheader("📈 Live session statistics")
    counts = Counter(e for e, _ in history.values())
    a, b, c = st.columns(3)
    a.metric("Clips analysed", len(history))
    b.metric("Most common", counts.most_common(1)[0][0].title())
    c.metric("Average confidence", f"{sum(p for _, p in history.values()) / len(history):.0%}")
    st.bar_chart(dict(counts))
