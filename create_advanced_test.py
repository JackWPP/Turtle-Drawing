#!/usr/bin/env python3
"""
Create a more complex test image with various shapes and colors.
"""

import cv2
import numpy as np

def create_advanced_test_image():
    """Create a more complex test image with multiple shapes and colors."""
    # Create a blank white image (600x400)
    image = np.ones((400, 600, 3), dtype=np.uint8) * 255

    # Background - light blue rectangle
    cv2.rectangle(image, (0, 0), (600, 400), (173, 216, 230), -1)

    # Sun - yellow circle in top right
    cv2.circle(image, (500, 80), 40, (255, 223, 0), -1)
    cv2.circle(image, (500, 80), 40, (255, 165, 0), 3)  # Orange outline

    # House - main structure
    cv2.rectangle(image, (150, 150), (350, 300), (139, 69, 19), -1)  # Brown house
    cv2.rectangle(image, (150, 150), (350, 300), (0, 0, 0), 3)       # Black outline

    # Roof - red triangle
    roof_points = np.array([[125, 150], [250, 80], [375, 150]], np.int32)
    cv2.fillPoly(image, [roof_points], (220, 20, 60))  # Red roof
    cv2.polylines(image, [roof_points], True, (0, 0, 0), 3)  # Black outline

    # Door - dark brown rectangle
    cv2.rectangle(image, (225, 220), (275, 300), (101, 67, 33), -1)  # Dark brown door
    cv2.rectangle(image, (225, 220), (275, 300), (0, 0, 0), 2)       # Black outline

    # Windows - blue squares
    cv2.rectangle(image, (170, 180), (210, 220), (135, 206, 250), -1)  # Left window
    cv2.rectangle(image, (170, 180), (210, 220), (0, 0, 0), 2)         # Black outline
    cv2.line(image, (190, 180), (190, 220), (0, 0, 0), 2)              # Window cross
    cv2.line(image, (170, 200), (210, 200), (0, 0, 0), 2)              # Window cross

    cv2.rectangle(image, (290, 180), (330, 220), (135, 206, 250), -1)  # Right window
    cv2.rectangle(image, (290, 180), (330, 220), (0, 0, 0), 2)         # Black outline
    cv2.line(image, (310, 180), (310, 220), (0, 0, 0), 2)              # Window cross
    cv2.line(image, (290, 200), (330, 200), (0, 0, 0), 2)              # Window cross

    # Tree - green circle on brown trunk
    cv2.rectangle(image, (420, 250), (450, 300), (139, 69, 19), -1)    # Brown trunk
    cv2.rectangle(image, (420, 250), (450, 300), (0, 0, 0), 2)         # Black outline
    cv2.circle(image, (435, 230), 35, (34, 139, 34), -1)               # Green tree top
    cv2.circle(image, (435, 230), 35, (0, 100, 0), 3)                  # Dark green outline

    # Grass - green rectangle at bottom
    cv2.rectangle(image, (0, 320), (600, 400), (34, 139, 34), -1)      # Green grass

    # Path - gray rectangle to house
    cv2.rectangle(image, (230, 300), (270, 400), (128, 128, 128), -1)  # Gray path

    # Flowers - small colored circles
    # Red flowers
    cv2.circle(image, (100, 350), 8, (255, 0, 0), -1)   # Red flower 1
    cv2.circle(image, (150, 360), 8, (255, 0, 0), -1)   # Red flower 2
    cv2.circle(image, (500, 340), 8, (255, 0, 0), -1)   # Red flower 3

    # Yellow flowers
    cv2.circle(image, (120, 370), 8, (255, 255, 0), -1) # Yellow flower 1
    cv2.circle(image, (480, 360), 8, (255, 255, 0), -1) # Yellow flower 2

    # White clouds
    cv2.circle(image, (100, 50), 20, (255, 255, 255), -1)   # Cloud 1 part 1
    cv2.circle(image, (120, 50), 25, (255, 255, 255), -1)   # Cloud 1 part 2
    cv2.circle(image, (140, 50), 20, (255, 255, 255), -1)   # Cloud 1 part 3

    cv2.circle(image, (300, 60), 18, (255, 255, 255), -1)   # Cloud 2 part 1
    cv2.circle(image, (318, 60), 22, (255, 255, 255), -1)   # Cloud 2 part 2

    # Save the image
    cv2.imwrite('examples/advanced_test.png', image)
    print("Advanced test image created: examples/advanced_test.png")

if __name__ == "__main__":
    create_advanced_test_image()