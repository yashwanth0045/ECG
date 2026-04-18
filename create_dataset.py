import os
import cv2
import numpy as np
import pandas as pd

# --- CONFIGURATION (Fixed for your folder structure) ---
# Path: dataset -> ecg_data_new_version -> ecg data new version
dataset_root = os.path.join("dataset", "ecg_data_new_version", "ecg data new version")

output_csv = "Final_ECG_Dataset.csv"

# These match your screenshot exactly
categories = [
    "normal_ecg_images",
    "myocardial_infarction_ecg_images",
    "abnormal_heartbeat_ecg_images",
    "post_mi_history_ecg_images"
]


def digitize_image(image_path):
    img = cv2.imread(image_path, 0)
    if img is None: return None

    # Clean background
    _, thresh = cv2.threshold(img, 100, 255, cv2.THRESH_BINARY)

    # Extract Data (Simplified)
    signal = []
    height, width = thresh.shape
    target_len = 200  # Resize for consistency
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

    return signal


# --- MAIN LOOP ---
data_rows = []
labels = []

print(f"Looking for images in: {dataset_root}")
print("Starting batch processing...")

for category in categories:
    folder_path = os.path.join(dataset_root, category)

    if not os.path.exists(folder_path):
        print(f"ERROR: Could not find folder: {folder_path}")
        continue

    print(f"Processing: {category}...")

    # Limit to 50 images per class for speed
    # Remove [:50] if you want to scan ALL images (takes longer)
    images = os.listdir(folder_path)

    for filename in images:
        if filename.endswith(".jpg"):
            full_path = os.path.join(folder_path, filename)

            values = digitize_image(full_path)
            if values:
                data_rows.append(values)
                labels.append(category)

# Save the file
if len(data_rows) > 0:
    df = pd.DataFrame(data_rows)
    df["Label"] = labels
    df.to_csv(output_csv, index=False)
    print("------------------------------------------------")
    print(f"SUCCESS! Created '{output_csv}' with {len(df)} patients.")
else:
    print("Failed to find any images. Check your folder paths.")