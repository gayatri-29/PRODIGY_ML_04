# PRODIGY_Task4
# ✋ Hand Gesture Recognition using CNN

A deep learning project that recognizes **hand gestures** from grayscale images using a **Convolutional Neural Network (CNN)** built with TensorFlow/Keras.

---

## 📌 Overview
- Images resized to **64×64**
- Converted to grayscale and normalized
- Multi-class classification using **CNN**
- Model trained, evaluated, and saved for reuse

---

## 🛠 Tech Stack
- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Scikit-learn
- Matplotlib

---

## 📂 Gestures Supported
10 hand gesture classes including:
`palm`, `fist`, `thumb`, `index`, `ok`, `down`, etc.

---

## 📊 Results
- **Training Accuracy:** ~99%
- **Test Accuracy:** ~100%
- Accuracy & loss curves visualized
- Detailed classification report generated

---

## 🚀 Features
- CNN with Conv2D, MaxPooling, Dropout
- Label encoding & categorical classification
- Gesture prediction from new images
- Trained model saved as `gesture_cnn_model.h5`

---

## ▶️ Run
```bash
python task4.py
