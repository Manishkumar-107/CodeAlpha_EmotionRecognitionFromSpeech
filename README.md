# Emotion Recognition from Speech

CodeAlpha Machine Learning Internship, Task 2.

Classifies speech into neutral, happy, sad, angry, fearful, disgust or surprised.

## Pipeline
Audio → 16 kHz, silence trim, 3 s → MFCC + Δ + ΔΔ (120 features)
→ 3 CNN blocks → BiLSTM → attention pooling → 7 classes

## Highlights
- **Speaker-independent split:** test voices are never heard during training
- Waveform augmentation and SpecAugment
- Class-weighted loss, label smoothing, early stopping
- Accuracy, macro-F1, UAR and a confusion matrix
- Command-line prediction and a Streamlit demo with microphone input

## Datasets
Download any of these and unzip inside `data/`:
- [RAVDESS](https://zenodo.org/records/1188976) (use `Audio_Speech_Actors_01-24.zip`)
- [TESS](https://doi.org/10.5683/SP2/E8H2MF)
- [EMO-DB](http://emodb.bilderbar.info/)

RAVDESS or EMO-DB is required, because TESS has only two speakers and is used
for training only. Check each dataset's licence before using it.

## Run
```bash
pip install -r requirements.txt
python -m ser.train --data data
python -m ser.predict path/to/clip.wav
streamlit run app.py
python -m pytest -q
```

## Results
Fill in after training (values are in `outputs/metrics.json`).

| Accuracy | Macro-F1 | UAR |
|---|---|---|
| – | – | – |

## Limitations
The datasets are mostly acted speech, so real-world accuracy will be lower.
