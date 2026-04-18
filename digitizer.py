import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os

def extract_signal_from_image(image_path):
    """Convert ECG image (one lead) to time-voltage signal"""
    img = cv2.imread(image_path)

    if img is None:
        print(f"Error: Could not load {image_path}")
        return None, None

    # 1️⃣ Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 2️⃣ Remove grid background
    _, binary = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)

    # 3️⃣ Edge detection (detect waveform)
    edges = cv2.Canny(binary, 50, 150)

    # 4️⃣ Convert waveform to signal (average vertical pixel positions)
    signal = np.mean(edges, axis=0)

    # 5️⃣ Normalize between -1 and 1 (ECG voltage scale)
    signal = (signal - np.min(signal)) / (np.max(signal) - np.min(signal))
    signal = signal * 2 - 1

    # 6️⃣ Time mapping (assume 500 samples = 1 sec)
    time = np.linspace(0, len(signal) / 500, len(signal))

    return time, signal


def process_all_leads(input_folder, output_folder):
    """Process each lead image and save signals as CSV and graph"""
    os.makedirs(output_folder, exist_ok=True)

    for filename in os.listdir(input_folder):
        if filename.endswith(".jpg") or filename.endswith(".png"):
            lead_name = filename.split('.')[0]
            filepath = os.path.join(input_folder, filename)

            time, voltage = extract_signal_from_image(filepath)

            if time is not None:
                # 🔹 Save as CSV
                df = pd.DataFrame({"Time": time, "Voltage": voltage})
                csv_path = os.path.join(output_folder, f"{lead_name}.csv")
                df.to_csv(csv_path, index=False)
                print(f"Saved: {csv_path}")

                # 🔹 Plot and show
                plt.figure(figsize=(8, 3))
                plt.plot(time, voltage)
                plt.title(f"Digitized ECG - {lead_name}")
                plt.xlabel("Time (sec)")
                plt.ylabel("Voltage (normalized)")
                plt.tight_layout()
                plt.show()

    print("Digitization completed for all leads.")


if __name__ == "__main__":
    input_folder = "output/"   # contains Lead_I.jpg, Lead_II.jpg ...
    output_folder = "digitized_signals/"

    process_all_leads(input_folder, output_folder)
