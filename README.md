<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&height=180&section=header&text=Speech%20Emotion%20AI&fontSize=42&animation=fadeIn" width="100%" alt="Speech Emotion AI"/>

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&size=22&pause=1000&center=true&vCenter=true&width=600&lines=Emotion+Recognition+from+Speech;CNN+%2B+BiLSTM+%2B+Attention;CodeAlpha+ML+Internship+Task+2" alt="Animated title"/>

[![Live Demo](https://img.shields.io/badge/Live_Demo-Open_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](YOUR_APP_LINK)

![Tests](https://github.com/Manishkumar-107/CodeAlpha_EmotionRecognitionFromSpeech/actions/workflows/tests.yml/badge.svg)
![Stars](https://img.shields.io/github/stars/Manishkumar-107/CodeAlpha_EmotionRecognitionFromSpeech?style=flat)
![Forks](https://img.shields.io/github/forks/Manishkumar-107/CodeAlpha_EmotionRecognitionFromSpeech?style=flat)
![Last commit](https://img.shields.io/github/last-commit/Manishkumar-107/CodeAlpha_EmotionRecognitionFromSpeech)
![Repo size](https://img.shields.io/github/repo-size/Manishkumar-107/CodeAlpha_EmotionRecognitionFromSpeech)

## 🛠️ Skills Used
<img src="https://skillicons.dev/icons?i=py,pytorch,sklearn,git,github,githubactions" alt="Python, PyTorch, Scikit-learn, Git, GitHub, GitHub Actions"/>

</div>


## 🎯 Objective
Recognize human emotions (e.g., happy, angry, sad) from speech audio using deep learning.

## ✨ Key Features
- 🎵 MFCC, delta and delta-delta audio features
- 🤖 CNN + Bidirectional LSTM with attention
- 🔀 Speaker-independent testing (test voices are never heard in training)
- 🔊 Data augmentation (noise, gain, time shift, SpecAugment)
- 🎤 Web demo with WAV upload and microphone recording

## 📂 Datasets
The reported results use **[RAVDESS](https://zenodo.org/records/1188976)**.
The code can also read [TESS](https://doi.org/10.5683/SP2/E8H2MF) and [EMO-DB](http://emodb.bilderbar.info/).

## ⚙️ Technologies
Python · PyTorch · Librosa · NumPy · Scikit-learn · Matplotlib · Streamlit

## 🔄 Workflow
Audio → Preprocessing → MFCC features → CNN + BiLSTM → Emotion

## 🎭 Emotion Categories
😊 Happy · 😢 Sad · 😠 Angry · 😐 Neutral · 😨 Fearful · 🤢 Disgust · 😲 Surprised

## 🚀 How to Run
Download the RAVDESS speech files into `data/`, then:

```bash
pip install -r requirements.txt
python -m ser.train --data data
streamlit run app.py
```

## 📊 Results
Test set: 240 RAVDESS clips from unseen speakers.

| Accuracy | Macro-F1 | UAR |
|---|---|---|
| 71% | 0.71 | 0.72 |

Happy and sad are the hardest classes.

### Baseline confusion matrix
![Baseline confusion matrix](outputs/confusion_matrix.png)

## ⚠️ Limitations
The model is trained on acted English speech, so real-world accuracy may be lower.

## 🔮 Future Enhancements
- Improve accuracy with more data and pretrained speech models
- Real-time streaming recognition
- Support for multiple languages

<div align="center">

⭐ Thanks for visiting my project!

</div>

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&height=100&section=footer" width="100%" alt="footer"/>
