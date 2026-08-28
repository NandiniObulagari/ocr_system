import idx2numpy
import numpy as np
import cv2
import os

# Paths to EMNIST files
images_path = "data/EMNIST/raw/emnist-balanced-train-images-idx3-ubyte"
labels_path = "data/EMNIST/raw/emnist-balanced-train-labels-idx1-ubyte"

# Load dataset
images = idx2numpy.convert_from_file(images_path)
labels = idx2numpy.convert_from_file(labels_path)

print("Images shape:", images.shape)

# Create output folder
output_dir = "emnist_images"
os.makedirs(output_dir, exist_ok=True)

for i in range(100):   # change to len(images) if you want all
    img = images[i]

    # Fix EMNIST rotation
    img = np.rot90(img)
    img = np.fliplr(img)

    label = labels[i]

    # Create label folder
    label_folder = os.path.join(output_dir, str(label))
    os.makedirs(label_folder, exist_ok=True)

    # Save image
    filename = os.path.join(label_folder, f"img_{i}.png")
    cv2.imwrite(filename, img)

print("Images saved!")