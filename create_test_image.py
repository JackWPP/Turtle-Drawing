#!/usr/bin/env python3
"""
Create a simple test image for testing the converter.
"""

import cv2
import numpy as np

def create_test_image():
    """Create a simple test image with basic shapes."""
    # Create a blank white image (500x500)
    image = np.ones((500, 500, 3), dtype=np.uint8) * 255

    # Draw a red circle
    cv2.circle(image, (250, 200), 80, (255, 0, 0), -1)  # Filled red circle

    # Draw a blue rectangle
    cv2.rectangle(image, (150, 300), (350, 400), (0, 0, 255), -1)  # Filled blue rectangle

    # Draw a green triangle
    points = np.array([[250, 100], [200, 180], [300, 180]], np.int32)
    cv2.fillPoly(image, [points], (0, 255, 0))

    # Add some black outlines (strokes)
    cv2.circle(image, (250, 200), 80, (0, 0, 0), 3)  # Black circle outline
    cv2.rectangle(image, (150, 300), (350, 400), (0, 0, 0), 3)  # Black rectangle outline
    cv2.polylines(image, [points], True, (0, 0, 0), 3)  # Black triangle outline

    # Save the image
    cv2.imwrite('examples/test_image.png', image)
    print("Test image created: examples/test_image.png")

if __name__ == "__main__":
    create_test_image()