import cv2
import matplotlib.pyplot as plt
import os

# Load ECG image
def load_image(path):
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(f"Image not found: {path}")
    return image

# Preprocess image (grayscale + threshold)
def preprocess_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 150, 255, cv2.THRESH_BINARY_INV)
    return thresh

# Extract specific lead based on coordinates
def extract_lead(image, box):
    x1, y1, x2, y2 = box
    return image[y1:y2, x1:x2]

# Approximate bounding boxes - adjust after checking cropped results
lead_boxes = {
    "Lead_I":   (100, 150, 900, 350),
    "Lead_II":  (100, 350, 900, 550),
    "Lead_III": (100, 550, 900, 750),
    "aVR":      (100, 750, 900, 950),
    "aVL":      (100, 950, 900, 1150),
    "aVF":      (100, 1150, 900, 1350),
    "V1":       (950, 150, 1600, 350),
    "V2":       (950, 350, 1600, 550),
    "V3":       (950, 550, 1600, 750),
    "V4":       (950, 750, 1600, 950),
    "V5":       (950, 950, 1600, 1150),
    "V6":       (950, 1150, 1600, 1350)
}

def digitize_all_leads(image_path):
    image = load_image(image_path)
    preprocessed = preprocess_image(image)

    all_leads = {}
    os.makedirs("output", exist_ok=True)  # Create output folder if not exists

    # Show original ECG
    plt.figure(figsize=(10, 6))
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title("Original ECG Image")
    plt.axis('off')
    plt.show()

    # Loop through all 12 leads
    for lead_name, box in lead_boxes.items():
        lead_img = extract_lead(preprocessed, box)

        # Show extracted lead region
        plt.imshow(lead_img, cmap='gray')
        plt.title(lead_name)
        plt.axis('off')
        plt.show()

        all_leads[lead_name] = lead_img

        # 🔹 Save each lead image to output/
        output_path = f"output/{lead_name}.jpg"
        cv2.imwrite(output_path, lead_img)
        print(f"Saved: {output_path}")

    return all_leads

# Main Method
if __name__ == "__main__":
    img_path = "data/take1.jpg"  # make sure your ECG image is in data/ folder

    try:
        signals = digitize_all_leads(img_path)
        print("All 12 leads extracted and saved in output/ folder.")
    except FileNotFoundError as e:
        print(e)
