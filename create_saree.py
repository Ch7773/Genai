import cv2
import numpy as np
import os

os.makedirs("static/sarees", exist_ok=True)

# Create transparent image (RGBA)
height = 900
width = 500

saree = np.zeros((height, width, 4), dtype=np.uint8)

# Main saree body (pink)
saree[:, :, 0] = 180  # Blue
saree[:, :, 1] = 105  # Green
saree[:, :, 2] = 255  # Red
saree[:, :, 3] = 255  # Alpha (fully visible)

# Gold border
saree[:, 0:40, 0:3] = (0, 215, 255)
saree[:, -40:, 0:3] = (0, 215, 255)

cv2.imwrite("static/sarees/saree1.png", saree)

print("Transparent saree PNG created successfully!")