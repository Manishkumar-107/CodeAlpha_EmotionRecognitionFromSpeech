"""Web demo: streamlit run app.py"""
import base64
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import streamlit as st

from ser.config import SAMPLE_RATE
from ser.features import load_audio
from ser.predict import load_model, predict

EMOJI = {"neutral": "😐", "happy": "😊", "sad": "😢", "angry": "😠",
         "fearful": "😨", "disgust": "🤢", "surprised": "😲"}

st.set_page_config(page_title="Speech Emotion AI", page_icon="🎙️", layout="centered")

def background():
    """Animated SVG: speaker, sound waves, neural network and bars."""
    def wave(amp, freq, phase):
        pts = []
        for i in range(87):
            t = i / 86
            y = 562 + amp * math.sin(math.pi * t) ** 2 * math.sin(freq * t + phase)
            pts.append(f"{262 + i * 10},{y:.0f}")
        return "M" + " L".join(pts)

    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 900" '
           'preserveAspectRatio="xMidYMid slice"><rect width="1600" height="900" fill="#0d0b1e"/>'
           '<path fill="#1b2a63" stroke="#7cc4ff" stroke-width="4" d="M0 190C130 190 225 260 232 350'
           'C234 375 226 385 232 400L285 480Q292 500 245 506Q240 524 264 542L240 560L258 576'
           'Q238 600 244 630Q250 682 185 672Q150 675 155 760L160 900L0 900Z"/>']
    for color, amp, freq, dur in [("#ff6fa5", 110, 34, 3), ("#a97bff", 160, 25, 4),
                                  ("#6fd3ff", 80, 47, 2.5)]:
        frames = ";".join(wave(amp, freq, k * math.pi / 4) for k in range(9))
        svg.append(f'<path fill="none" stroke="{color}" stroke-width="3" opacity=".75">'
                   f'<animate attributeName="d" dur="{dur}s" repeatCount="indefinite" '
                   f'values="{frames}"/></path>')
    layers = [[(1150 + c * 60, 562 - (n - 1) * 30 + r * 60) for r in range(n)]
              for c, n in enumerate([4, 5, 4, 2])]
    for a, b in zip(layers, layers[1:]):
        svg += [f'<line x1="{p[0]}" y1="{p[1]}" x2="{q[0]}" y2="{q[1]}" stroke="#8f7fd0" '
                'opacity=".35"/>' for p in a for q in b]
    for c, layer in enumerate(layers):
        svg += [f'<circle cx="{x}" cy="{y}" r="9" fill="#d9a7ff"><animate attributeName="opacity" '
                f'values=".25;1;.25" dur="1.8s" begin="{c * .3 + r * .1:.1f}s" '
                'repeatCount="indefinite"/></circle>' for r, (x, y) in enumerate(layer)]
    for i, color in enumerate(["#ff8a95", "#ffb765", "#5fb3b3", "#9b66d6"]):
        h = [70, 190, 110, 150][i]
        svg.append(f'<g transform="translate({1390 + i * 48} 670) scale(1 -1)">'
                   f'<rect width="32" height="{h}" rx="4" fill="{color}"><animate '
                   f'attributeName="height" values="{h};{h * .4:.0f};{h * 1.2:.0f};{h}" '
                   f'dur="{2 + i * .4:.1f}s" repeatCount="indefinite"/></rect></g>')
    svg.append("</svg>")
    return base64.b64encode("".join(svg).encode()).decode()


bars = "".join(f"<i style='animation-delay:{i * 0.09:.2f}s'></i>" for i in range(24))
floating = "".join(
    f"<img src='https://skillicons.dev/icons?i={name}' alt='' "
    f"style='left:{5 + i * 16}%; animation-duration:{16 + i % 3 * 5}s; "
    f"animation-delay:-{i * 4}s'>"
    for i, name in enumerate(["py", "pytorch", "sklearn", "git", "github", "githubactions"]))

st.markdown(f"""
<style>
.stApp {{background:#0d0b1e url("data:image/svg+xml;base64,{background()}")
  center/cover fixed no-repeat;}}
.block-container {{background:rgba(13,11,30,.68); border-radius:24px; margin-top:40px;
  padding:32px !important;}}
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

st.subheader("📈 Live session statistics")
counts = Counter(e for e, _ in history.values())
a, b, c = st.columns(3)
a.metric("Clips analysed", len(history))
b.metric("Most common", counts.most_common(1)[0][0].title() if counts else "—")
c.metric("Average confidence",
         f"{sum(p for _, p in history.values()) / len(history):.0%}" if history else "—")
st.bar_chart({e: counts.get(e, 0) for e in EMOJI})
