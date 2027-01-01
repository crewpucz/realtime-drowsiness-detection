# Drowsiness Detection System

Real-time driver drowsiness detection using CNN + MediaPipe facial landmarks, built with Streamlit.

![Streamlit](https://img.shields.io/badge/Streamlit-1.45-FF4B4B)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16-orange)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10-0097A7)
![OpenCV](https://img.shields.io/badge/OpenCV-4.11-5C3EE8)

## How It Works

1. MediaPipe detects 468 facial landmarks in real-time
2. Eye regions are automatically cropped from the landmarks
3. A MobileNetV2 CNN classifies each eye as Open or Closed
4. Alert is triggered if both eyes remain closed for 10 consecutive frames

## Files

| File | Description |
|------|-------------|
| `app.py` | Main Streamlit application |
| `drowsiness_model.h5` | Trained MobileNetV2 model |
| `face_landmarker.task` | MediaPipe face landmark model |
| `class_indices.json` | Class label mapping |
| `style.css` | Custom UI styles |

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
