# 🚗 Driver Drowsiness Detection

This project detects driver drowsiness in real-time using Deep Learning and Computer Vision.

---

## 🔍 Features
- Eye closure detection (Open / Closed)
- Yawning detection using CNN
- Real-time webcam monitoring
- Alert message when driver is drowsy
- Alarm sound alert

---

## 🧠 Technologies Used
- Python
- TensorFlow / Keras
- OpenCV
- NumPy

---

## 📁 Project Structure
driver_drowsiness_detection/
├── preprocessing/
├── model/
├── haarcascades/
├── real_time_detection.py
├── requirements.txt
├── README.md
└── .gitignore

---

## ⚙️ Setup & Installation (Step-by-Step Commands)

### 1️⃣ Go to Project Folder
```bash
cd driver_drowsiness_detection
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python real_time_detection.py