# 🛡️ SafeStep

### AI-Based Elderly Fall Detection and Emergency Alert System

SafeStep is an intelligent computer vision system designed to detect **falls in elderly individuals** using video input.
It combines modern AI techniques with a real-time dashboard to provide **accurate detection, reduced false alarms, and emergency response features**.

---

## 🚀 Features

* 🎯 **Fall Detection using YOLO (v8, v12, v26)**
* 🧍 **Posture Detection using MediaPipe (Standing / Sitting / Lying)**
* 🧠 **Smart Fall Confirmation Logic**
* ⏱️ **Inactivity Monitoring (10s delay)**
* 🚨 **Emergency Alert System**
* 📸 **Automatic Screenshot Capture**
* 📊 **CSV Event Logging**
* 🔊 **Alarm Sound on Alert**
* 🖥️ **Streamlit Dashboard (Frontend UI)**

---

## 🧠 Technologies Used

* Python
* OpenCV
* Ultralytics YOLO (v8, v12, v26)
* MediaPipe
* NumPy
* Streamlit

---

## 📂 Project Structure

```
SafeStep/
│
├── app.py                # Streamlit frontend dashboard
├── detect.py             # Main detection pipeline
├── train_yolo.py         # Model training script
├── config.py             # Configuration settings
├── metrics.py            # Model comparison (optional)
├── requirements.txt
├── README.md
│
├── modules/
│   ├── pose_estimator.py
│   ├── fall_logic.py
│   ├── alert_system.py
│   └── event_logger.py
│
├── dataset/
│   └── fall_dataset/
│       └── data.yaml
│
├── screenshots/
│   └── sample.png
│
└── logs/
```

---

## ⚙️ Installation

### 1. Clone the repository

```
git clone https://github.com/your-username/SafeStep.git
cd SafeStep
```

### 2. Create virtual environment

```
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```
pip install -r requirements.txt
```

---

## ▶️ How to Run

### 🔹 Run Detection (Backend)

```
python detect.py
```

### 🔹 Run Frontend Dashboard

```
streamlit run app.py
```

---

## 🧪 Model Training

To train a model:

```
python train_yolo.py
```

You can switch models in `config.py`:

```
BASE_MODEL = "yolov8n.pt"
BASE_MODEL = "yolo12n.pt"
BASE_MODEL = "yolo26n.pt"
```

---

## 📊 Model Comparison

Three models were trained and compared:

* YOLOv8n
* YOLO12n
* YOLO26n

Evaluation metrics:

* Precision
* Recall
* mAP@0.5
* mAP@0.5:0.95
* Inference Speed

The best-performing model was selected for deployment in SafeStep.

---

## 🖥️ Dashboard Preview

* Live video processing
* Posture detection
* System status (SAFE / FALL / ALERT)
* Event logs
* Alert screenshots

*(Add your screenshots here)*

---

## ⚠️ Note

* Dataset images are not included due to size limitations
* Trained model weights (.pt files) are not included
* You can train your own model using `train_yolo.py`

---

## 🎯 Future Improvements

* Real-time CCTV integration
* Mobile app alerts
* Cloud deployment
* Multi-person tracking
* SMS/Email notifications

---

## 👨‍💻 Author

**Mohamed Arsath**

---

## 📌 Conclusion

SafeStep demonstrates how AI and computer vision can be used to build a **real-world elderly safety monitoring system**.
By combining detection, posture analysis, and smart alert logic, it provides a **reliable and practical solution** for fall detection.

---
