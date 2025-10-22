#!/usr/bin/env python3
"""
Precise Fix Image to Turtle Drawing Converter

This version specifically targets the gray artifact issue while preserving
all the good quality of the balanced version.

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


# Copy the balanced converter but with precise fixes for gray artifacts
class PreciseFixConverter:
    """Precise fix converter that targets gray artifacts specifically."""

    def __init__(self, target_width=500):
        """
        Initialize the precise fix converter.

        Args:
            target_width (int): Target width for image processing (default: 500)
        """
        self.target_width = target_width
        self.processed_data = []

    def load_and_preprocess_image(self, image_path):
        """Load and preprocess the input image."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")

        # Read image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Cannot read image file: {image_path}")

        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Calculate new height maintaining aspect ratio
        height, width = image.shape[:2]
        aspect_ratio = height / width
        target_height = int(self.target_width * aspect_ratio)

        # Resize image
        resized_image = cv2.resize(image, (self.target_width, target_height))

        print(f"Image loaded: {width}x{height} -> resized to {self.target_width}x{target_height}")
        return resized_image

    def quantize_colors(self, image, n_colors=16):
        """Reduce image colors using K-Means clustering."""
        # Reshape image for K-Means
        pixels = image.reshape(-1, 3)

        # Apply K-Means clustering
        kmeans = KMeans(n_clusters=n_colors, random_state=42, n_init=10)
        kmeans.fit(pixels)

        # Get dominant colors
        dominant_colors = kmeans.cluster_centers_.astype(int)

        # Create quantized image
        quantized_pixels = kmeans.cluster_centers_[kmeans.labels_].astype(int)
        quantized_image = quantized_pixels.reshape(image.shape)

        print(f"Colors quantized from {len(np.unique(pixels.reshape(-1, 3), axis=0))} to {n_colors}")
        return quantized_image, dominant_colors

    def detect_circle(self, contour):
        """Detect if a contour represents a circle."""
        if len(contour) < 6:
            return False, None, None

        # Convert to floating point for accurate calculations
        contour_float = contour.astype(np.float32)

        # Fit minimum enclosing circle
        (center_x, center_y), radius = cv2.minEnclosingCircle(contour_float)

        # Skip very small circles
        if radius < 5:
            return False, None, None

        # Calculate contour area and circle area
        contour_area = cv2.contourArea(contour)
        circle_area = math.pi * radius * radius

        # Calculate area ratio
        area_ratio = contour_area / circle_area if circle_area > 0 else 0

        # More lenient criteria for circle detection
        is_circle = 0.6 < area_ratio < 1.4

        # Additional check: verify circularity using perimeter
        if is_circle:
            perimeter = cv2.arcLength(contour, True)
            if perimeter > 0:
                circularity = 4 * math.pi * contour_area / (perimeter * perimeter)
                if circularity > 0.5:  # More lenient threshold
                    return True, (int(center_x), int(center_y)), int(radius)

        return False, None, None

    def detect_rectangle(self, contour):
        """Detect if a contour represents a rectangle."""
        if len(contour) < 4:
            return False, None

        # Approximate contour to polygon
        epsilon = 0.02 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)

        # Check if it has 4 corners
        if len(approx) == 4:
            # Check if it's convex
            if cv2.isContourConvex(approx):
                return True, approx.reshape(-1, 2).tolist()

        return False, None

    def detect_triangle(self, contour):
        """Detect if a contour represents a triangle."""
        if len(contour) < 3:
            return False, None

        # Approximate contour to polygon
        epsilon = 0.03 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)

        # Check if it has 3 corners
        if len(approx) == 3:
            return True, approx.reshape(-1, 2).tolist()

        return False, None

    def should_filter_contour(self, contour, color):
        """
        Precise filtering logic to remove gray artifacts while preserving quality.

        This is the key fix - only filter specific problematic contours.
        """
        # Get contour properties
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)

        # Calculate color characteristics
        avg_brightness = np.mean(color)

        # Filter criteria for gray artifacts:
        # 1. Small area (likely noise fragments)
        # 2. Gray/dark colors (the problematic colors)
        # 3. Low complexity (simple shapes that are noise)
        if area < 100 and avg_brightness < 100:
            # Check if it's a simple noise fragment
            if perimeter > 0:
                compactness = 4 * math.pi * area / (perimeter * perimeter)
                # Very low or very high compactness for small gray areas indicates noise
                if compactness < 0.3 or compactness > 1.5:
                    return True

        # Additional filter: very small dark gray contours
        if area < 50 and avg_brightness < 60:
            return True

        return False

    def smart_contour_processing(self, contour, height, width):
        """Intelligently process contour based on its shape type."""
        result = {
            'shape_type': 'polygon',
            'path': [],
            'shape_data': None
        }

        # Detect circle
        is_circle, center, radius = self.detect_circle(contour)
        if is_circle:
            result['shape_type'] = 'circle'
            turtle_x = int(center[0] - width // 2)
            turtle_y = int(height // 2 - center[1])
            result['shape_data'] = {
                'center': [turtle_x, turtle_y],
                'radius': radius
            }
            return result

        # Detect rectangle
        is_rect, corners = self.detect_rectangle(contour)
        if is_rect:
            result['shape_type'] = 'rectangle'
            turtle_corners = []
            for corner in corners:
                x, y = corner
                turtle_x = int(x - width // 2)
                turtle_y = int(height // 2 - y)
                turtle_corners.append([turtle_x, turtle_y])
            result['shape_data'] = {'corners': turtle_corners}
            return result

        # Detect triangle
        is_triangle, corners = self.detect_triangle(contour)
        if is_triangle:
            result['shape_type'] = 'triangle'
            turtle_corners = []
            for corner in corners:
                x, y = corner
                turtle_x = int(x - width // 2)
                turtle_y = int(height // 2 - y)
                turtle_corners.append([turtle_x, turtle_y])
            result['shape_data'] = {'corners': turtle_corners}
            return result

        # For other shapes, use moderate simplification
        epsilon = 0.01 * cv2.arcLength(contour, True)
        simplified_contour = cv2.approxPolyDP(contour, epsilon, True)

        # Convert to turtle coordinates
        path_points = []
        for point in simplified_contour:
            x, y = point[0]
            turtle_x = int(x - width // 2)
            turtle_y = int(height // 2 - y)
            path_points.append([turtle_x, turtle_y])

        result['path'] = path_points
        return result

    def extract_precise_contours(self, quantized_image, dominant_colors):
        """Extract contours with precise filtering of gray artifacts."""
        height, width = quantized_image.shape[:2]
        contour_data = []

        # Process each dominant color
        for i, color in enumerate(dominant_colors):
            # Create mask for this color
            mask = np.all(quantized_image == color, axis=2).astype(np.uint8) * 255

            # Find contours
            contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

            if hierarchy is None:
                continue

            hierarchy = hierarchy[0]

            # Process each contour
            for j, contour in enumerate(contours):
                # Skip very small contours
                if cv2.contourArea(contour) < 10:
                    continue

                # **PRECISE FIX**: Apply selective filtering for gray artifacts
                if self.should_filter_contour(contour, color):
                    continue  # Skip this problematic contour

                # Determine if this is a fill or stroke
                color_brightness = np.sum(color)
                avg_brightness = color_brightness / 3
                is_stroke = (avg_brightness < 50) or (avg_brightness < 80 and cv2.contourArea(contour) < 500)
                contour_type = 'stroke' if is_stroke else 'fill'

                # Determine layer order
                layer_order = i if is_stroke else i + len(dominant_colors)

                # Smart contour processing
                processed = self.smart_contour_processing(contour, height, width)

                contour_info = {
                    'color': tuple(int(c) for c in color),
                    'type': contour_type,
                    'layer_order': layer_order,
                    'shape_type': processed['shape_type'],
                    'shape_data': processed['shape_data'],
                    'path': processed['path'],
                    'hierarchy': hierarchy[j].tolist() if j < len(hierarchy) else [0, 0, 0, 0]
                }

                # Convert shape data coordinates to turtle system
                if processed['shape_type'] == 'circle' and processed['shape_data']:
                    center = processed['shape_data']['center']
                    contour_info['shape_data'] = {
                        'center': [center[0] - width // 2, height // 2 - center[1]],
                        'radius': processed['shape_data']['radius']
                    }
                elif processed['shape_type'] in ['rectangle', 'triangle'] and processed['shape_data']:
                    corners = processed['shape_data']['corners']
                    turtle_corners = []
                    for corner in corners:
                        x, y = corner
                        turtle_corners.append([x - width // 2, height // 2 - y])
                    contour_info['shape_data'] = {'corners': turtle_corners}

                contour_data.append(contour_info)

        # Sort by layer order
        contour_data.sort(key=lambda x: x['layer_order'])

        print(f"Extracted {len(contour_data)} precise contours (gray artifacts filtered) from {len(dominant_colors)} color regions")
        return contour_data

    def generate_precise_turtle_code(self, contour_data, output_path):
        """Generate turtle drawing code with the same quality as balanced version."""
        code_lines = []

        # Add header
        code_lines.append('#!/usr/bin/env python3')
        code_lines.append('"""')
        code_lines.append('Precise Fix Turtle Drawing Script - Gray Artifacts Removed')
        code_lines.append(f'Generated by Precise Fix Image to Turtle Converter')
        code_lines.append('"""')
        code_lines.append('')
        code_lines.append('import turtle')
        code_lines.append('')

        # Add setup code
        code_lines.append('# Setup turtle with performance optimizations')
        code_lines.append('t = turtle.Turtle()')
        code_lines.append('screen = turtle.Screen()')
        code_lines.append('screen.title("Precise Fix Drawing - Gray Artifacts Removed")')
        code_lines.append(f'screen.setup(width={self.target_width}, height={self.target_width})')
        code_lines.append('screen.tracer(0, 0)  # Disable animation for instant rendering')
        code_lines.append('t.speed(0)  # Maximum drawing speed')
        code_lines.append('t.hideturtle()  # Hide turtle cursor')
        code_lines.append('')

        # Add drawing functions (same as balanced version)
        code_lines.append('# Shape-specific drawing functions')
        code_lines.append('def draw_circle(center_x, center_y, radius, color, line_width=1, is_fill=False):')
        code_lines.append('    """Draw a perfect circle using turtle circle method."""')
        code_lines.append('    if radius <= 0:')
        code_lines.append('        return')
        code_lines.append('    ')
        code_lines.append('    # Set colors')
        code_lines.append('    rgb_color = tuple(c/255.0 for c in color)')
        code_lines.append('    t.pencolor(rgb_color)')
        code_lines.append('    if is_fill:')
        code_lines.append('        t.fillcolor(rgb_color)')
        code_lines.append('    ')
        code_lines.append('    # Set line width')
        code_lines.append('    t.width(line_width)')
        code_lines.append('    ')
        code_lines.append('    # Move to circle starting position')
        code_lines.append('    t.penup()')
        code_lines.append('    t.goto(center_x, center_y - radius)')
        code_lines.append('    t.pendown()')
        code_lines.append('    ')
        code_lines.append('    # Draw circle')
        code_lines.append('    if is_fill:')
        code_lines.append('        t.begin_fill()')
        code_lines.append('    t.circle(radius)')
        code_lines.append('    if is_fill:')
        code_lines.append('        t.end_fill()')
        code_lines.append('    ')
        code_lines.append('    t.penup()')
        code_lines.append('')

        code_lines.append('def draw_rectangle(corners, color, line_width=1, is_fill=False):')
        code_lines.append('    """Draw a rectangle from corner points."""')
        code_lines.append('    if not corners or len(corners) != 4:')
        code_lines.append('        return')
        code_lines.append('    ')
        code_lines.append('    # Set colors')
        code_lines.append('    rgb_color = tuple(c/255.0 for c in color)')
        code_lines.append('    t.pencolor(rgb_color)')
        code_lines.append('    if is_fill:')
        code_lines.append('        t.fillcolor(rgb_color)')
        code_lines.append('    ')
        code_lines.append('    # Set line width')
        code_lines.append('    t.width(line_width)')
        code_lines.append('    ')
        code_lines.append('    # Move to starting position')
        code_lines.append('    t.penup()')
        code_lines.append('    t.goto(corners[0][0], corners[0][1])')
        code_lines.append('    t.pendown()')
        code_lines.append('    ')
        code_lines.append('    # Draw rectangle')
        code_lines.append('    if is_fill:')
        code_lines.append('        t.begin_fill()')
        code_lines.append('    for corner in corners[1:] + [corners[0]]:')
        code_lines.append('        t.goto(corner[0], corner[1])')
        code_lines.append('    if is_fill:')
        code_lines.append('        t.end_fill()')
        code_lines.append('    ')
        code_lines.append('    t.penup()')
        code_lines.append('')

        code_lines.append('def draw_triangle(corners, color, line_width=1, is_fill=False):')
        code_lines.append('    """Draw a triangle from corner points."""')
        code_lines.append('    if not corners or len(corners) != 3:')
        code_lines.append('        return')
        code_lines.append('    ')
        code_lines.append('    # Set colors')
        code_lines.append('    rgb_color = tuple(c/255.0 for c in color)')
        code_lines.append('    t.pencolor(rgb_color)')
        code_lines.append('    if is_fill:')
        code_lines.append('        t.fillcolor(rgb_color)')
        code_lines.append('    ')
        code_lines.append('    # Set line width')
        code_lines.append('    t.width(line_width)')
        code_lines.append('    ')
        code_lines.append('    # Move to starting position')
        code_lines.append('    t.penup()')
        code_lines.append('    t.goto(corners[0][0], corners[0][1])')
        code_lines.append('    t.pendown()')
        code_lines.append('    ')
        code_lines.append('    # Draw triangle')
        code_lines.append('    if is_fill:')
        code_lines.append('        t.begin_fill()')
        code_lines.append('    for corner in corners[1:] + [corners[0]]:')
        code_lines.append('        t.goto(corner[0], corner[1])')
        code_lines.append('    if is_fill:')
        code_lines.append('        t.end_fill()')
        code_lines.append('    ')
        code_lines.append('    t.penup()')
        code_lines.append('')

        code_lines.append('def draw_polygon(path, color, line_width=1, is_fill=False):')
        code_lines.append('    """Draw a general polygon path."""')
        code_lines.append('    if not path or len(path) < 2:')
        code_lines.append('        return')
        code_lines.append('    ')
        code_lines.append('    # Set colors')
        code_lines.append('    rgb_color = tuple(c/255.0 for c in color)')
        code_lines.append('    t.pencolor(rgb_color)')
        code_lines.append('    if is_fill:')
        code_lines.append('        t.fillcolor(rgb_color)')
        code_lines.append('    ')
        code_lines.append('    # Set line width')
        code_lines.append('    t.width(line_width)')
        code_lines.append('    ')
        code_lines.append('    # Move to starting position')
        code_lines.append('    t.penup()')
        code_lines.append('    t.goto(path[0][0], path[0][1])')
        code_lines.append('    t.pendown()')
        code_lines.append('    ')
        code_lines.append('    # Draw polygon')
        code_lines.append('    if is_fill:')
        code_lines.append('        t.begin_fill()')
        code_lines.append('    for point in path[1:] + [path[0]]:')
        code_lines.append('        t.goto(point[0], point[1])')
        code_lines.append('    if is_fill:')
        code_lines.append('        t.end_fill()')
        code_lines.append('    ')
        code_lines.append('    t.penup()')
        code_lines.append('')
        code_lines.append('')

        # Add main drawing code
        code_lines.append('# Main drawing code')
        code_lines.append('def main():')
        code_lines.append('    """Main drawing function."""')
        code_lines.append('    print("Starting precise fix drawing (gray artifacts removed)...")')
        code_lines.append('    ')

        # Counters for different shape types
        shape_counts = {'circle': 0, 'rectangle': 0, 'triangle': 0, 'polygon': 0}

        # Generate drawing commands for each contour
        for i, contour in enumerate(contour_data):
            color_str = contour['color']
            is_fill = contour['type'] == 'fill'
            line_width = 3 if not is_fill else 1
            shape_type = contour['shape_type']

            shape_counts[shape_type] += 1
            shape_number = shape_counts[shape_type]

            if shape_type == 'circle':
                # Draw circle
                center = contour['shape_data']['center']
                radius = contour['shape_data']['radius']
                code_lines.append(f'    # Drawing circle {shape_number}: {contour["type"]} with color {color_str}')
                code_lines.append(f'    draw_circle({center[0]}, {center[1]}, {radius}, {color_str}, line_width={line_width}, is_fill={is_fill})')

            elif shape_type == 'rectangle':
                # Draw rectangle
                corners = contour['shape_data']['corners']
                code_lines.append(f'    # Drawing rectangle {shape_number}: {contour["type"]} with color {color_str}')
                code_lines.append(f'    draw_rectangle({corners}, {color_str}, line_width={line_width}, is_fill={is_fill})')

            elif shape_type == 'triangle':
                # Draw triangle
                corners = contour['shape_data']['corners']
                code_lines.append(f'    # Drawing triangle {shape_number}: {contour["type"]} with color {color_str}')
                code_lines.append(f'    draw_triangle({corners}, {color_str}, line_width={line_width}, is_fill={is_fill})')

            else:  # polygon
                # Draw general polygon
                path = contour['path']
                code_lines.append(f'    # Drawing polygon {shape_number}: {contour["type"]} with color {color_str}')
                code_lines.append(f'    path_{shape_number} = {path}')
                code_lines.append(f'    draw_polygon(path_{shape_number}, {color_str}, line_width={line_width}, is_fill={is_fill})')

            code_lines.append('')

        # Add final screen update
        code_lines.append('    # Update screen to show the complete drawing')
        code_lines.append('    screen.update()')
        code_lines.append(f'    print(f"Precise drawing complete! Circles: {shape_counts["circle"]}, Rectangles: {shape_counts["rectangle"]}, Triangles: {shape_counts["triangle"]}, Polygons: {shape_counts["polygon"]}")')
        code_lines.append('    print("Gray artifacts have been precisely removed!")')
        code_lines.append('')
        code_lines.append('')

        # Add entry point
        code_lines.append('if __name__ == "__main__":')
        code_lines.append('    main()')
        code_lines.append('    turtle.done()')

        # Write code to file
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(code_lines))

        print(f"Precise fix turtle drawing script generated: {output_path}")

    def convert_image_to_turtle_precise(self, input_path, output_path, n_colors=16):
        """Main conversion method with precise gray artifact removal."""
        try:
            print(f"Starting precise fix conversion: {input_path} -> {output_path}")
            print(f"Using balanced processing with precise gray artifact filtering, {n_colors} colors")

            # Load and preprocess image
            image = self.load_and_preprocess_image(input_path)

            # Quantize colors
            quantized_image, dominant_colors = self.quantize_colors(image, n_colors)

            # Extract precise contours with gray artifact filtering
            contour_data = self.extract_precise_contours(quantized_image, dominant_colors)

            # Generate precise turtle code
            self.generate_precise_turtle_code(contour_data, output_path)

            print(f"Precise fix conversion completed successfully!")
            print(f"Generated precise script: {output_path}")
            print(f"Run 'python {output_path}' to see the drawing with gray artifacts removed.")

        except Exception as e:
            print(f"Error during precise fix conversion: {str(e)}")
            sys.exit(1)


def main():
    """Main entry point for the precise fix converter."""
    parser = argparse.ArgumentParser(
        description='Precise fix converter that removes gray artifacts while preserving quality',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  python converter_precise_fix.py --input image.jpg --output drawing_precise.py
  python converter_precise_fix.py --input complex.png --output art_precise.py --colors 16
        '''
    )

    parser.add_argument('--input', '-i', required=True,
                       help='Input image path (JPG, PNG)')
    parser.add_argument('--output', '-o', required=True,
                       help='Output Python script path')
    parser.add_argument('--colors', '-c', type=int, default=16,
                       help='Number of colors for quantization (default: 16)')
    parser.add_argument('--width', '-w', type=int, default=500,
                       help='Target image width for processing (default: 500)')

    args = parser.parse_args()

    # Validate arguments
    if args.colors < 2 or args.colors > 256:
        print("Error: Number of colors must be between 2 and 256")
        sys.exit(1)

    if args.width < 100 or args.width > 2000:
        print("Error: Target width must be between 100 and 2000")
        sys.exit(1)

    # Create precise fix converter and run conversion
    converter = PreciseFixConverter(target_width=args.width)
    converter.convert_image_to_turtle_precise(args.input, args.output, args.colors)


if __name__ == "__main__":
    main()