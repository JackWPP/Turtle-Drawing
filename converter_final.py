#!/usr/bin/env python3
"""
Final Image to Turtle Drawing Converter

This definitive version aims for a near-perfect conversion by implementing an advanced
stroke/fill separation logic, adaptive smoothing, and artifact filtering. It mimics
the human artist's process of filling colors first, then drawing outlines.

Author: Generated with Claude Code
Date: 2025-10-22
"""

import argparse
import cv2
import numpy as np
from sklearn.cluster import KMeans
import os
import sys
import math
from scipy.interpolate import splprep, splev

class FinalImageToTurtleConverter:
    """
    The definitive converter that intelligently separates strokes from fills
    to produce clean, artist-like turtle drawings.
    """

    def __init__(self, target_width=500):
        self.target_width = target_width
        self.original_image_gray = None
        self.edge_map = None

    def load_and_preprocess_image(self, image_path):
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")

        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Cannot read image file: {image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Apply bilateral filter for edge-preserving smoothing
        image = cv2.bilateralFilter(image, 9, 75, 75)

        height, width = image.shape[:2]
        aspect_ratio = height / width
        target_height = int(self.target_width * aspect_ratio)

        # Store a grayscale version for edge detection
        self.original_image_gray = cv2.cvtColor(cv2.resize(image, (self.target_width, target_height)), cv2.COLOR_RGB2GRAY)

        resized_image = cv2.resize(image, (self.target_width, target_height), interpolation=cv2.INTER_AREA)
        print(f"Image loaded and preprocessed: {width}x{height} -> {self.target_width}x{target_height}")
        return resized_image

    def create_edge_map(self):
        """
        Creates a Canny edge map from the grayscale image to identify true strokes.
        """
        print("Creating edge map for stroke detection...")
        # Use adaptive thresholds for Canny edge detection
        median_intensity = np.median(self.original_image_gray)
        lower_threshold = int(max(0, 0.7 * median_intensity))
        upper_threshold = int(min(255, 1.3 * median_intensity))
        
        self.edge_map = cv2.Canny(self.original_image_gray, lower_threshold, upper_threshold)
        
        # Dilate the edges slightly to make matching easier
        kernel = np.ones((2,2), np.uint8)
        self.edge_map = cv2.dilate(self.edge_map, kernel, iterations=1)
        print("Edge map created.")

    def quantize_colors(self, image, n_colors=16):
        pixels = image.reshape(-1, 3)
        kmeans = KMeans(n_clusters=n_colors, random_state=42, n_init=10)
        kmeans.fit(pixels)
        dominant_colors = kmeans.cluster_centers_.astype(int)
        quantized_pixels = kmeans.cluster_centers_[kmeans.labels_].astype(int)
        quantized_image = quantized_pixels.reshape(image.shape)
        print(f"Colors quantized to {n_colors} dominant colors.")
        return quantized_image.astype(np.uint8), dominant_colors

    def is_stroke_contour(self, contour):
        """
        Determines if a contour is a stroke by checking its overlap with the edge map.
        """
        # Create a mask for the contour
        mask = np.zeros(self.edge_map.shape, dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, 1)

        # Find where the contour and edge map overlap
        overlap = cv2.bitwise_and(mask, self.edge_map)
        
        # If a significant portion of the contour overlaps with an edge, it's a stroke
        overlap_pixels = np.sum(overlap > 0)
        contour_pixels = np.sum(mask > 0)

        if contour_pixels == 0:
            return False
            
        return (overlap_pixels / contour_pixels) > 0.5

    def simplify_and_smooth_path(self, contour, is_stroke):
        """
        Applies adaptive simplification and smoothing based on contour type.
        """
        if len(contour) < 4:
            return contour.reshape(-1, 2).tolist()

        if is_stroke:
            # For strokes, prioritize smoothness
            epsilon = 0.005 * cv2.arcLength(contour, True)
            simplified = cv2.approxPolyDP(contour, epsilon, True)
            
            points = simplified.reshape(-1, 2)
            if len(points) < 4:
                return points.tolist()

            try:
                # Spline interpolation for smooth curves
                tck, u = splprep([points[:, 0], points[:, 1]], s=1.0, per=0)
                u_new = np.linspace(u.min(), u.max(), 50)
                x_new, y_new = splev(u_new, tck, der=0)
                return np.column_stack((x_new, y_new)).astype(int).tolist()
            except:
                return points.tolist() # Fallback
        else:
            # For fills, prioritize shape accuracy with moderate simplification
            epsilon = 0.008 * cv2.arcLength(contour, True)
            simplified = cv2.approxPolyDP(contour, epsilon, True)
            return simplified.reshape(-1, 2).tolist()

    def extract_and_classify_contours(self, quantized_image, dominant_colors):
        height, width = quantized_image.shape[:2]
        all_contours_data = []

        for i, color in enumerate(dominant_colors):
            mask = cv2.inRange(quantized_image, color, color)
            contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

            if hierarchy is None:
                continue

            for j, contour in enumerate(contours):
                area = cv2.contourArea(contour)
                if area < 15:  # Artifact filtering
                    continue

                is_stroke = self.is_stroke_contour(contour)
                
                # Refined stroke classification
                color_brightness = np.mean(color)
                if color_brightness < 40 and area < 500: # Dark, relatively small shapes are likely strokes
                    is_stroke = True

                path_points = self.simplify_and_smooth_path(contour, is_stroke)

                # Convert coordinates to Turtle system
                turtle_path = [[int(x - width / 2), int(height / 2 - y)] for x, y in path_points]

                # Layer order: Fills first, then strokes
                layer_order = 1 if is_stroke else 0

                all_contours_data.append({
                    'color': tuple(int(c) for c in color),
                    'path': turtle_path,
                    'type': 'stroke' if is_stroke else 'fill',
                    'layer_order': layer_order,
                    'area': area
                })

        # Sort by layer (fills then strokes), and by area (larger first)
        all_contours_data.sort(key=lambda c: (c['layer_order'], -c['area']))
        
        print(f"Extracted and classified {len(all_contours_data)} contours.")
        return all_contours_data

    def generate_turtle_code(self, contour_data, output_path):
        height, width = self.original_image_gray.shape
        
        code = [
            "#!/usr/bin/env python3",
            "import turtle",
            "",
            "# --- Setup ---",
            "screen = turtle.Screen()",
            f"screen.setup({width}, {height})",
            "screen.title('Final Turtle Drawing')",
            "screen.tracer(0, 0)",
            "t = turtle.Turtle()",
            "t.speed(0)",
            "t.hideturtle()",
            "",
            "def draw_fill(path, color):",
            "    t.penup()",
            "    t.goto(path[0])",
            "    t.pendown()",
            "    t.color(tuple(c/255.0 for c in color))",
            "    t.begin_fill()",
            "    for point in path[1:]:",
            "        t.goto(point)",
            "    t.goto(path[0]) # Close the shape",
            "    t.end_fill()",
            "",
            "def draw_stroke(path, color):",
            "    t.penup()",
            "    t.goto(path[0])",
            "    t.pendown()",
            "    t.color(tuple(c/255.0 for c in color))",
            "    t.width(2)",
            "    for point in path[1:]:",
            "        t.goto(point)",
            "",
            "# --- Drawing ---",
            "print('Starting drawing...')",
        ]

        for contour in contour_data:
            path_str = str(contour['path'])
            color_str = str(contour['color'])
            if contour['type'] == 'fill':
                code.append(f"draw_fill({path_str}, {color_str})")
            else: # stroke
                code.append(f"draw_stroke({path_str}, {color_str})")

        code.extend([
            "",
            "# --- Finalize ---",
            "screen.update()",
            "print('Drawing complete!')",
            "turtle.done()"
        ])

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(code))
        print(f"Final turtle script generated: {output_path}")

    def convert(self, input_path, output_path, n_colors=16):
        try:
            image = self.load_and_preprocess_image(input_path)
            self.create_edge_map()
            quantized_image, dominant_colors = self.quantize_colors(image, n_colors)
            contour_data = self.extract_and_classify_contours(quantized_image, dominant_colors)
            self.generate_turtle_code(contour_data, output_path)
            print(f"\nConversion successful!")
            print(f"Run 'python {output_path}' to see the final drawing.")
        except Exception as e:
            print(f"An error occurred: {e}")
            sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description='Final Image to Turtle Drawing Converter')
    parser.add_argument('-i', '--input', required=True, help='Input image path')
    parser.add_argument('-o', '--output', required=True, help='Output Python script path')
    parser.add_argument('-c', '--colors', type=int, default=24, help='Number of colors (default: 24)')
    parser.add_argument('-w', '--width', type=int, default=600, help='Processing width (default: 600)')
    args = parser.parse_args()

    if not (2 <= args.colors <= 256):
        print("Error: Number of colors must be between 2 and 256.")
        sys.exit(1)

    converter = FinalImageToTurtleConverter(target_width=args.width)
    converter.convert(args.input, args.output, args.colors)

if __name__ == "__main__":
    main()
