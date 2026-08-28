import torch
import numpy as np
import matplotlib.pyplot as plt
import cv2

# -------------------------
# LOAD DATASET
# -------------------------

data = torch.load("src/data/processed/train.pt", weights_only=False)

image, label = data[0]

img = image.squeeze().numpy()


# -------------------------
# BASIC CHARACTERISTICS
# -------------------------

foreground_pixels = np.sum(img > 0)
background_pixels = np.sum(img == 0)

pixel_density = foreground_pixels / img.size

print("\n=== BASIC IMAGE INFO ===")
print("Image size:", img.shape)
print("Foreground pixels:", foreground_pixels)
print("Background pixels:", background_pixels)
print("Pixel density:", pixel_density)


# -------------------------
# BOUNDING BOX
# -------------------------

coords = np.column_stack(np.where(img > 0))

y0, x0 = coords.min(axis=0)
y1, x1 = coords.max(axis=0)

height = y1 - y0
width = x1 - x0

print("\n=== BOUNDING BOX ===")
print("Height:", height)
print("Width:", width)


# -------------------------
# CENTER OF MASS
# -------------------------

y_coords, x_coords = np.where(img > 0)

center_x = np.mean(x_coords)
center_y = np.mean(y_coords)

print("\n=== CENTER OF CHARACTER ===")
print("Center X:", center_x)
print("Center Y:", center_y)


# -------------------------
# STROKE THICKNESS
# -------------------------

binary = (img > 0).astype("uint8") * 255

try:
    skeleton = cv2.ximgproc.thinning(binary)
except:
    skeleton = cv2.Canny(binary, 50, 150)

stroke_pixels = np.sum(binary == 255)
skeleton_pixels = np.sum(skeleton > 0)

stroke_thickness = stroke_pixels / max(skeleton_pixels, 1)

print("\n=== STROKE INFO ===")
print("Stroke pixels:", stroke_pixels)
print("Skeleton pixels:", skeleton_pixels)
print("Estimated stroke thickness:", stroke_thickness)


# -------------------------
# VISUALIZATION
# -------------------------

plt.figure(figsize=(10,4))

plt.subplot(1,3,1)
plt.title("Original Character")
plt.imshow(img, cmap="gray")

plt.subplot(1,3,2)
plt.title("Binary")
plt.imshow(binary, cmap="gray")

plt.subplot(1,3,3)
plt.title("Skeleton / Edges")
plt.imshow(skeleton, cmap="gray")

plt.show()