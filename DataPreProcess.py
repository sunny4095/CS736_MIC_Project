import os
import cv2
import numpy as np
from tqdm import tqdm

# Paths
base_dir = "FIVES"
image_dir = os.path.join(base_dir, "images")
mask_dir = os.path.join(base_dir, "masks")

out_img_dir = "test_data/images"
out_mask_dir = "test_data/masks"

os.makedirs(out_img_dir, exist_ok=True)
os.makedirs(out_mask_dir, exist_ok=True)

# CLAHE setup
clahe = cv2.createCLAHE(clipLimit=0.2, tileGridSize=(32, 32))

# Helper function
def process_image(img_path):
    img = cv2.imread(img_path)  # BGR
    img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_CUBIC)

    # Extract green channel
    green = img[:, :, 1]

    # Apply CLAHE
    green = clahe.apply(green)

    # Normalize to [0, 1]
    green = green.astype(np.float32) / 255.0

    # Convert back to 0–255 for saving
    green = (green * 255).astype(np.uint8)

    return green

def process_mask(mask_path):
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.resize(mask, (512, 512), interpolation=cv2.INTER_NEAREST)

    # Ensure binary (important for segmentation)
    mask = (mask > 127).astype(np.uint8) * 255

    return mask


# Dataset groups
groups = [
    (1, 10, 'A'),
    (51, 60, 'D'),
    (101, 110, 'G'),
    (151, 160, 'N')
]

counter = 1

for start, end, label in groups:
    for i in tqdm(range(start, end + 1), desc=f"Processing {label}"):

        filename = f"test_{i}_{label}.png"

        img_path = os.path.join(image_dir, filename)
        mask_path = os.path.join(mask_dir, filename)

        if not os.path.exists(img_path) or not os.path.exists(mask_path):
            print(f"Skipping missing: {filename}")
            continue

        img = process_image(img_path)
        mask = process_mask(mask_path)

        out_name = f"{counter:03d}.png"

        cv2.imwrite(os.path.join(out_img_dir, out_name), img)
        cv2.imwrite(os.path.join(out_mask_dir, out_name), mask)

        counter += 1

print("Done! Total images processed:", counter - 1)