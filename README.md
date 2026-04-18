# 🫀 Comprehensive Project Guide: AI ECG Analyzer

Welcome to the ultimate guide for your 12-Lead ECG Analysis project. This document serves as the master blueprint explaining the architecture, the machine learning pipeline, the web interface, and the exact steps to operate and expand upon this application.

---

## 1. Project Overview

The objective of this project is to build a full-stack, AI-powered diagnostic tool capable of converting raw, physical photographs of ECGs into digital numerical signals, and then passing those signals into an Artificial Intelligence model (XGBoost) to detect life-threatening cardiac ailments such as **Myocardial Infarction** and **Arrhythmia**.

The project merges three major disciplines:
- **Computer Vision (OpenCV):** To remove backgrounds, grid lines, and digitize the traces.
- **Machine Learning (XGBoost):** To classify the structure of the heartbeat.
- **Web Development (Streamlit):** To present an interactive, beautiful dashboard for medical professionals.

---

## 2. The Data Flow Pipeline

Understanding how data moves through this application is critical. 

### Phase A: Dataset Creation (`create_dataset.py`)
1. Scans the raw images inside `dataset/ecg_data_new_version`.
2. Uses OpenCV thresholding to erase the background grid and mathematically trace the black heartbeat lines.
3. Maps the physical heights of pixels into a 1-Dimensional Array containing exactly 200 values (this is your digital ECG wave).
4. Exports all the numerical waves into a master tabular file: `Final_ECG_Dataset.csv`.

### Phase B: AI Training (`train_model.py`)
1. Reads `Final_ECG_Dataset.csv`.
2. Encodes text labels (e.g., "Normal" -> 0, "Myocardial Infarction" -> 1) using `LabelEncoder`.
3. Scales the numeric voltage values using `StandardScaler` so that the XGBoost AI can learn efficiently without struggling with extreme numbers.
4. Trains an XGBoost classifier and exports the brains of the AI as three files: `ecg_model.pkl`, `label_encoder.pkl`, and `scaler.pkl`.

### Phase C: The Live App (`app.py`)
1. User uploads a brand new ECG scan to the Streamlit UI.
2. The image goes through the exact same physical trace-extraction logic to pull out the 1D signal.
3. The raw signal is scaled and predicted by the `.pkl` XGBoost model.
4. Concurrently, the extracted signal is passed through a **Savitzky-Golay Filter** (`scipy.signal.savgol_filter`). This *cleans and smooths* the jagged pixel noise exclusively for the human UI and the `find_peaks()` calculation, ensuring the Doctor sees a pristine plot and receives an accurate BPM metric. 

---

## 3. Core File Directory

> **Note:** All of these files exist in your root directory and actively power the system.

*   **`app.py`**: The main execution file. It controls the Streamlit Dashboard, the login system, the PDF report generator, the database saving mechanism, and the real-time AI inference.
*   **`train_model.py`**: The machine learning trainer. Run this ONLY if you update your dataset.
*   **`create_dataset.py`**: The computer vision scraper. It transforms folders of JPEGs into the master CSV file.
*   **`digitizer.py`**: A low-level mathematical helper script meant to test the image-to-voltage extraction process manually. 
*   **`ecg_records.json`**: Your running NoSQL database. Every scan processed on `app.py` is saved here to persist history.
*   **`.pkl` files**: The frozen, pre-trained AI brain (`ecg_model.pkl`, `label_encoder.pkl`, `scaler.pkl`).

---

## 4. How to Run the Project

### Step 1: Activate Environment
Make sure your Python virtual environment is running to access the installed libraries.
```bash
.venv\Scripts\activate
```

### Step 2: The Core Application
To boot up the user interface that Doctors will use, run the Streamlit command on the `app.py` file:
```bash
streamlit run app.py
```
> **Demo Credentials:** 
> Username: `doctor` | Password: `123`

### Step 3: Retraining the Model (When Necessary)
If you ever download new ECG images into your `dataset` folder, you must rebuild the AI pipeline to teach it about the new data:
```bash
# 1. Regenerates Final_ECG_Dataset.csv
python create_dataset.py

# 2. Learns from the new CSV and rebuilds ecg_model.pkl
python train_model.py 
```

---

## 5. Recently Integrated Enhancements 

### Savitzky-Golay UI Optimization
We recently patched a major architectural flaw in `app.py`. Previously, the dashboard graph and the BPM logic received the raw, pixel-jagged signal from OpenCV.  

By introducing a **post-inference branch**, the system now isolates the Machine Learning input from the Graphic UI input. The ML model receives the raw pixel-noise it expects, avoiding any need to retrain the model. However, the Human interface (and the Heart Rate peak-finding math) runs on a uniquely smoothed Polynomial vector. This yields medical-grade diagnostic visuals while maintaining backward-compatible AI inferences.
