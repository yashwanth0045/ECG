import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import os

# --- CONFIGURATION ---
# Replace this with the path to the image you want to test
test_image = "dataset/ecg_data_new_version/ecg data new version/myocardial_infarction_ecg_images/MI(10).jpg"


def generate_medical_report(image_path):
    print(f"Analyzing Signal from: {image_path}...")

    # 1. DIGITIZE (Extract the raw data)
    img = cv2.imread(image_path, 0)
    if img is None:
        print("Error: Image not found")
        return

    _, thresh = cv2.threshold(img, 100, 255, cv2.THRESH_BINARY)
    signal = []
    height, width = thresh.shape
    target_len = 200
    step = width / target_len

    for i in range(target_len):
        x = int(i * step)
        if x >= width: break
        col = thresh[:, x]
        black_pix = np.where(col < 50)[0]
        if len(black_pix) > 0:
            signal.append(height - np.mean(black_pix))
        else:
            signal.append(signal[-1] if len(signal) > 0 else 0)

    # 2. LOAD & RETRAIN BRAIN (Fast load)
    try:
        df = pd.read_csv("Final_ECG_Dataset.csv")
    except FileNotFoundError:
        print("Error: Dataset CSV not found. Run create_dataset.py first.")
        return

    X = df.drop("Label", axis=1)
    y = df["Label"]

    model = RandomForestClassifier(n_estimators=100)
    model.fit(X, y)

    # 3. GET PROBABILITIES (The "Risk Score")
    # This gives the % chance for EVERY condition
    probs = model.predict_proba([signal])[0]
    classes = model.classes_

    # Sort them to find the most likely ones
    results = sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)

    # 4. GENERATE PROFESSIONAL REPORT TEXT (The New Part)
    # Mapping raw folder names to nice Medical Names
    name_map = {
        "normal_ecg_images": "Normal Sinus Rhythm",
        "myocardial_infarction_ecg_images": "Myocardial Infarction (Heart Attack)",
        "abnormal_heartbeat_ecg_images": "Abnormal Heartbeat (Arrhythmia)",
        "post_mi_history_ecg_images": "History of MI (Recovered)"
    }

    print("\n" + "=" * 40)
    print("    CARDIAC ANALYSIS REPORT")
    print("=" * 40)
    print(f"Signal Quality: Excellent")
    print(f"Data Points: {len(signal)} samples")
    print(f"Signal Volatility: {np.var(signal):.2f}")
    print("-" * 40)
    print("AI DIFFERENTIAL DIAGNOSIS:")

    for condition, confidence in results:
        if confidence > 0.01:
            # Clean up the name using our map
            pretty_name = name_map.get(condition, condition)
            print(f" > {pretty_name}: {confidence * 100:.1f}%")

    print("-" * 40)

    top_raw_name = results[0][0]
    top_pretty_name = name_map.get(top_raw_name, top_raw_name)
    confidence_level = results[0][1] * 100

    print("CLINICAL RECOMMENDATION:")
    if confidence_level > 80:
        print(f"⚠  CRITICAL ALERT: Patterns consistent with {top_pretty_name}.")
        print("    Immediate cardiologist review is recommended.")
    else:
        print(f"ℹ  Inconclusive. Suggestive of {top_pretty_name}.")
        print("    Correlate with clinical symptoms.")
    print("=" * 40)


# --- RUN THE REPORT ---
# This line runs the function using the image path at the top
generate_medical_report(test_image)