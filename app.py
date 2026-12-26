"""Web demo: streamlit run app.py"""
import base64
import hashlib
import math
from collections import Counter
from pathlib import Path

import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoFeatureExtractor

from finetune import Net
from ser.config import EMOTIONS, SAMPLE_RATE
from ser.features import load_audio

# Change this to your Hugging Face model repository
HF_REPO = "YOUR_HF_USERNAME/speech-emotion-wavlm"
BASE_MODEL = "microsoft/wavlm-base-plus"
# Test scores of the uploaded model, from the finetune.py run
SCORES = {"accuracy": 0.75, "macro_f1": 0.74, "uar": 0.75}

EMOJI = {"neutral": "😐", "happy": "😊", "sad": "😢", "angry": "😠",
         "fearful": "😨", "disgust": "🤢", "surprised": "😲"}

st.set_page_config(page_title="Speech Emotion AI", page_icon="🎙️", layout="centered")

def background():
    """Return a data URI. Your own background.gif/jpg/png is used if present."""
    for name, mime in [("background.gif", "gif"), ("background.jpg", "jpeg"),
                       ("background.png", "png")]:
        if Path(name).exists():
            data = base64.b64encode(Path(name).read_bytes()).decode()
            return f"data:image/{mime};base64,{data}"

    def wave(y0, amp, freq, phase):
        pts = []
        for i in range(101):
            t = i / 100
            y = y0 + amp * math.sin(math.pi * t) * math.sin(freq * t + phase)
            pts.append(f"{i * 16},{y:.0f}")
        return "M" + " L".join(pts)

    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 900" '
           'preserveAspectRatio="xMidYMid slice"><defs><radialGradient id="g">'
           '<stop offset="0" stop-color="#2f8cff"/><stop offset="1" stop-color="#04123a"/>'
           '</radialGradient></defs><rect width="1600" height="900" fill="url(#g)"/>']
    for k in range(14):
        y0, amp, dur = 640 + (k % 3) * 25, 40 + k * 9, 3 + k % 4
        frames = ";".join(wave(y0, amp, 18 + k, j * math.pi / 4) for j in range(9))
        svg.append(f'<path fill="none" stroke="#bfe6ff" stroke-width="1.5" opacity=".3" '
                   f'd="{wave(y0, amp, 18 + k, 0)}"><animate attributeName="d" dur="{dur}s" '
                   f'repeatCount="indefinite" values="{frames}"/></path>')
    for k in range(3):
        svg.append(f'<circle cx="190" cy="300" r="60" fill="none" stroke="#8fd0ff" '
                   f'stroke-width="3"><animate attributeName="r" values="60;230" dur="3s" '
                   f'begin="{k}s" repeatCount="indefinite"/><animate attributeName="opacity" '
                   f'values=".9;0" dur="3s" begin="{k}s" repeatCount="indefinite"/></circle>')
    svg.append('<g fill="none" stroke="#fff" stroke-width="10" stroke-linecap="round">'
               '<rect x="165" y="245" width="50" height="90" rx="25" fill="#fff"/>'
               '<path d="M145 305a45 45 0 0 0 90 0M190 350v35M160 385h60"/></g></svg>')
    return "data:image/svg+xml;base64," + base64.b64encode("".join(svg).encode()).decode()


bars = "".join(f"<i style='animation-delay:{i * 0.09:.2f}s'></i>" for i in range(24))
floating = "".join(
    f"<span style='left:{3 + i * 14}%; animation-duration:{15 + i % 3 * 5}s; "
    f"animation-delay:-{i * 3}s'>{face}</span>"
    for i, face in enumerate(EMOJI.values()))
faces = "".join(f"<span title='{name}'>{face}</span>" for name, face in EMOJI.items())

st.markdown(f"""
<style>
.stApp {{background:#04123a url("{background()}")
  center/cover fixed no-repeat;}}
.block-container {{background:rgba(4,18,58,.62); border-radius:24px; margin-top:40px;
  padding:32px !important;}}
[data-testid="stHeader"] {{background:transparent;}}
.float {{position:fixed; inset:0; overflow:hidden; pointer-events:none; z-index:0;}}
.float span {{position:absolute; bottom:-60px; font-size:44px; opacity:0;
  animation:rise linear infinite;}}
[data-testid="stMetric"] {{background:rgba(255,255,255,.08); border-radius:16px; padding:14px;
  border:1px solid rgba(255,255,255,.18); backdrop-filter:blur(8px);
  transition:transform .25s;}}
[data-testid="stMetric"]:hover {{transform:translateY(-6px);}}
@keyframes rise {{0% {{transform:translateY(0) rotate(0); opacity:0}}
  10%,85% {{opacity:.35}} 100% {{transform:translateY(-110vh) rotate(360deg); opacity:0}}}}
.hero {{text-align:center; padding:28px 16px; border-radius:20px; color:white;
  background:linear-gradient(120deg,#0a2a7a,#2575fc,#22b8e6,#0a2a7a);
  background-size:300% 300%; animation:flow 9s ease infinite;}}
.hero h1 {{color:white; margin:0; padding:0;}}
.eq {{display:flex; justify-content:center; align-items:center; gap:5px; height:60px;}}
.eq i {{width:6px; height:12px; border-radius:4px; background:white;
  animation:beat 1s ease-in-out infinite;}}
.result {{text-align:center; font-size:72px; animation:pop .6s ease;}}
.icons {{display:flex; justify-content:center; flex-wrap:wrap; gap:16px;
  margin:16px 0; font-size:38px;}}
.icons span {{transition:transform .2s;}}
.icons span:hover {{transform:scale(1.4);}}
@keyframes flow {{0%,100% {{background-position:0 50%}} 50% {{background-position:100% 50%}}}}
@keyframes beat {{0%,100% {{height:12px}} 50% {{height:52px}}}}
@keyframes pop {{from {{transform:scale(.3); opacity:0}} to {{transform:scale(1); opacity:1}}}}
@media (prefers-reduced-motion: reduce) {{.stApp, .hero, .eq i, .result, .float span {{animation:none}}}}
</style>
<div class="float">{floating}</div>
<div class="hero"><h1>🎙️ Speech Emotion AI</h1>
<p>Upload or record English speech and see the predicted emotion</p>
<div class="eq">{bars}</div></div>
<div class="icons">{faces}</div>
""", unsafe_allow_html=True)

st.subheader("📊 Model statistics")
a, b, c = st.columns(3)
a.metric("Test accuracy", f"{SCORES['accuracy']:.0%}")
b.metric("Macro-F1", f"{SCORES['macro_f1']:.2f}")
c.metric("UAR", f"{SCORES['uar']:.2f}")


@st.cache_resource(show_spinner="Loading the model (first visit takes a few minutes)...")
def load_wavlm():
    model = Net(BASE_MODEL)
    weights = hf_hub_download(HF_REPO, "wavlm_emotion.pt")
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval(), AutoFeatureExtractor.from_pretrained(BASE_MODEL)


@torch.no_grad()
def predict(audio, model, processor):
    x = processor(load_audio(audio), sampling_rate=SAMPLE_RATE,
                  return_tensors="pt").input_values
    return dict(zip(EMOTIONS, model(x).softmax(1)[0].tolist()))


history = st.session_state.setdefault("history", {})

model, processor = load_wavlm()
upload_tab, record_tab = st.tabs(["📁 Upload", "🎤 Record"])
file = upload_tab.file_uploader("Upload a WAV file", type="wav")
recording = record_tab.audio_input("Record your voice")
audio = file or recording

if audio:
    data = audio.getvalue()
    st.audio(data)
    audio.seek(0)
    with st.spinner("Listening..."):
        probs = predict(audio, model, processor)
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

st.subheader("📈 Live session statistics")
counts = Counter(e for e, _ in history.values())
a, b, c = st.columns(3)
a.metric("Clips analysed", len(history))
b.metric("Most common", counts.most_common(1)[0][0].title() if counts else "—")
c.metric("Average confidence",
         f"{sum(p for _, p in history.values()) / len(history):.0%}" if history else "—")
st.bar_chart({e: counts.get(e, 0) for e in EMOJI})
