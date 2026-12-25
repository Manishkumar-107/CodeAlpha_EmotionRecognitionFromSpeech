<div align="center">

# 🎙️ Emotion Recognition from Speech

**CodeAlpha Machine Learning Internship · Task 2**

AI • Deep Learning • Speech Processing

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
| 46% | 0.44 | 0.47 |

Happy and sad are the hardest classes.

![Confusion matrix](outputs/confusion_matrix.png)

## ⚠️ Limitations
The model is trained on acted English speech, so real-world accuracy may be lower.

## 🔮 Future Enhancements
- Improve accuracy with more data and pretrained speech models
- Real-time streaming recognition
- Support for multiple languages

<div align="center">

⭐ Thanks for visiting my project!

</div>
