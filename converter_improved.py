#!/usr/bin/env python3
"""
Improved Image to Turtle Drawing Converter

This program converts raster images (JPG, PNG) into executable Python scripts
that use the turtle library to recreate the original image with improved
circle detection and smooth curve rendering.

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


class ImprovedImageToTurtleConverter:
    """Improved converter class with circle detection and smooth curve support."""

    def __init__(self, target_width=500):
        """
        Initialize the improved converter.

        Args:
            target_width (int): Target width for image processing (default: 500)
        """
        self.target_width = target_width
        self.processed_data = []

    def load_and_preprocess_image(self, image_path):
        """
        Load and preprocess the input image.

        Args:
            image_path (str): Path to the input image

        Returns:
            numpy.ndarray: Preprocessed image
        """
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
        """
        Reduce image colors using K-Means clustering.

        Args:
            image (numpy.ndarray): Input image
            n_colors (int): Number of colors to reduce to

        Returns:
            tuple: (quantized_image, dominant_colors)
        """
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
        """
        Detect if a contour represents a circle.

        Args:
            contour: OpenCV contour points

        Returns:
            tuple: (is_circle, center, radius) or (False, None, None)
        """
        if len(contour) < 8:  # Need enough points to detect a circle
            return False, None, None

        # Convert to floating point for accurate calculations
        contour_float = contour.astype(np.float32)

        # Fit minimum enclosing circle
        (center_x, center_y), radius = cv2.minEnclosingCircle(contour_float)

        # Calculate contour area and circle area
        contour_area = cv2.contourArea(contour)
        circle_area = math.pi * radius * radius

        # Calculate area ratio
        area_ratio = contour_area / circle_area if circle_area > 0 else 0

        # Check if contour is approximately circular
        # Area ratio should be close to 1 for a good circle
        is_circle = 0.7 < area_ratio < 1.3 and radius > 5

        if is_circle:
            return True, (int(center_x), int(center_y)), int(radius)

        return False, None, None

    def smooth_contour(self, points, smoothing_factor=0.02):
        """
        Apply smoothing to contour points using interpolation.

        Args:
            points: List of contour points
            smoothing_factor: Factor for smoothing intensity

        Returns:
            list: Smoothed contour points
        """
        if len(points) < 3:
            return points

        # Convert to numpy array for processing
        points_array = np.array(points)

        # Apply simple moving average smoothing
        window_size = max(3, len(points) // 10)
        if window_size % 2 == 0:
            window_size += 1

        # Pad the array for circular smoothing
        padded_points = np.pad(points_array, ((window_size//2, window_size//2), (0, 0)), mode='wrap')

        smoothed_points = []
        for i in range(len(points)):
            # Calculate moving average
            window = padded_points[i:i+window_size]
            avg_point = np.mean(window, axis=0)
            smoothed_points.append([int(avg_point[0]), int(avg_point[1])])

        return smoothed_points

    def interpolate_bezier(self, points, num_interpolated=20):
        """
        Interpolate smooth curve through points using simple Bezier-like interpolation.

        Args:
            points: List of control points
            num_interpolated: Number of points to generate between control points

        Returns:
            list: Interpolated smooth curve points
        """
        if len(points) < 2:
            return points

        if len(points) == 2:
            # Simple line interpolation
            p1, p2 = points
            interpolated = []
            for i in range(num_interpolated + 1):
                t = i / num_interpolated
                x = int(p1[0] + t * (p2[0] - p1[0]))
                y = int(p1[1] + t * (p2[1] - p1[1]))
                interpolated.append([x, y])
            return interpolated

        # For 3 or more points, create smooth curves
        smooth_curve = []
        n = len(points)

        for i in range(n):
            # Current, next, and next-next points (with wrapping)
            p0 = points[i]
            p1 = points[(i + 1) % n]
            p2 = points[(i + 2) % n]

            # Generate interpolated points between p0 and p1
            for j in range(num_interpolated):
                t = j / num_interpolated

                # Catmull-Rom spline interpolation
                if n >= 4:
                    p_prev = points[(i - 1) % n]
                    p_next = points[(i + 3) % n]

                    # Catmull-Rom spline formula
                    t2 = t * t
                    t3 = t2 * t

                    x = 0.5 * ((2 * p0[0]) +
                              (-p_prev[0] + p1[0]) * t +
                              (2*p_prev[0] - 5*p0[0] + 4*p1[0] - p2[0]) * t2 +
                              (-p_prev[0] + 3*p0[0] - 3*p1[0] + p2[0]) * t3)

                    y = 0.5 * ((2 * p0[1]) +
                              (-p_prev[1] + p1[1]) * t +
                              (2*p_prev[1] - 5*p0[1] + 4*p1[1] - p2[1]) * t2 +
                              (-p_prev[1] + 3*p0[1] - 3*p1[1] + p2[1]) * t3)
                else:
                    # Simple linear interpolation for fewer points
                    x = p0[0] + t * (p1[0] - p0[0])
                    y = p0[1] + t * (p1[1] - p0[1])

                smooth_curve.append([int(x), int(y)])

        return smooth_curve

    def extract_contours_improved(self, quantized_image, dominant_colors):
        """
        Extract and improve contours for each color region with shape detection.

        Args:
            quantized_image (numpy.ndarray): Color-quantized image
            dominant_colors (numpy.ndarray): Array of dominant RGB colors

        Returns:
            list: List of improved contour data dictionaries
        """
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

            hierarchy = hierarchy[0]  # Get the actual hierarchy array

            # Process each contour
            for j, contour in enumerate(contours):
                # Skip very small contours
                if cv2.contourArea(contour) < 10:
                    continue

                # Detect if this is a circle
                is_circle, circle_center, circle_radius = self.detect_circle(contour)

                # Determine if this is a fill or stroke
                is_stroke = np.sum(color) < 150  # Simple heuristic for dark colors
                contour_type = 'stroke' if is_stroke else 'fill'

                # Determine layer order (fills first, strokes last)
                layer_order = i if is_stroke else i + len(dominant_colors)

                # Convert contour points to turtle coordinates
                path_points = []
                for point in contour:
                    x, y = point[0]
                    # Convert from OpenCV coordinates to Turtle coordinates
                    turtle_x = int(x - width // 2)
                    turtle_y = int(height // 2 - y)
                    path_points.append([turtle_x, turtle_y])

                # Apply smoothing if it's not a circle
                if not is_circle and len(path_points) > 3:
                    # Simplify contour first
                    epsilon = 0.005 * cv2.arcLength(contour, True)  # Smaller epsilon for more detail
                    simplified_contour = cv2.approxPolyDP(contour, epsilon, True)

                    # Convert simplified points back to turtle coordinates
                    simplified_points = []
                    for point in simplified_contour:
                        x, y = point[0]
                        turtle_x = int(x - width // 2)
                        turtle_y = int(height // 2 - y)
                        simplified_points.append([turtle_x, turtle_y])

                    if len(simplified_points) > 2:
                        # Apply smoothing
                        smoothed_points = self.smooth_contour(simplified_points)
                        # Interpolate for smooth curves
                        path_points = self.interpolate_bezier(smoothed_points, num_interpolated=15)

                contour_info = {
                    'color': tuple(int(c) for c in color),
                    'path': path_points,
                    'type': contour_type,
                    'layer_order': layer_order,
                    'is_circle': is_circle,
                    'circle_center': [int(circle_center[0] - width // 2), int(height // 2 - circle_center[1])] if is_circle else None,
                    'circle_radius': circle_radius if is_circle else None,
                    'hierarchy': hierarchy[j].tolist() if j < len(hierarchy) else [0, 0, 0, 0]
                }

                contour_data.append(contour_info)

        # Sort by layer order
        contour_data.sort(key=lambda x: x['layer_order'])

        print(f"Extracted {len(contour_data)} improved contours from {len(dominant_colors)} color regions")
        return contour_data

    def generate_improved_turtle_code(self, contour_data, output_path):
        """
        Generate improved executable turtle drawing code with circle support.

        Args:
            contour_data (list): List of contour data dictionaries
            output_path (str): Path for the output Python script
        """
        code_lines = []

        # Add header
        code_lines.append('#!/usr/bin/env python3')
        code_lines.append('"""')
        code_lines.append('Auto-generated Improved Turtle Drawing Script')
        code_lines.append(f'Generated by Improved Image to Turtle Converter')
        code_lines.append('"""')
        code_lines.append('')
        code_lines.append('import turtle')
        code_lines.append('import math')
        code_lines.append('')

        # Add setup code with performance optimizations
        code_lines.append('# Setup turtle with performance optimizations')
        code_lines.append('t = turtle.Turtle()')
        code_lines.append('screen = turtle.Screen()')
        code_lines.append('screen.title("Generated Drawing - Improved Version")')
        code_lines.append(f'screen.setup(width={self.target_width}, height={self.target_width})')
        code_lines.append('screen.tracer(0, 0)  # Disable animation for instant rendering')
        code_lines.append('t.speed(0)  # Maximum drawing speed')
        code_lines.append('t.hideturtle()  # Hide turtle cursor')
        code_lines.append('')

        # Add improved drawing functions
        code_lines.append('# Improved drawing functions')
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

        code_lines.append('def draw_smooth_path(path, color, line_width=1, is_fill=False):')
        code_lines.append('    """Draw a smooth path with specified color and fill options."""')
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
        code_lines.append('    # Begin fill if needed')
        code_lines.append('    if is_fill:')
        code_lines.append('        t.begin_fill()')
        code_lines.append('    ')
        code_lines.append('    # Draw the smooth path')
        code_lines.append('    for x, y in path:')
        code_lines.append('        t.goto(x, y)')
        code_lines.append('    ')
        code_lines.append('    # Close the path if it\'s a fill')
        code_lines.append('    if is_fill and len(path) > 2:')
        code_lines.append('        t.goto(path[0][0], path[0][1])')
        code_lines.append('    ')
        code_lines.append('    # End fill if needed')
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
        code_lines.append('    print("Starting improved drawing...")')
        code_lines.append('    ')

        # Generate drawing commands for each contour
        circle_count = 0
        path_count = 0

        for i, contour in enumerate(contour_data):
            color_str = contour['color']
            is_fill = contour['type'] == 'fill'
            line_width = 3 if not is_fill else 1

            if contour.get('is_circle', False):
                # Draw a perfect circle
                circle_count += 1
                center = contour['circle_center']
                radius = contour['circle_radius']

                code_lines.append(f'    # Drawing circle {circle_count}: {contour["type"]} with color {color_str}')
                code_lines.append(f'    draw_circle({center[0]}, {center[1]}, {radius}, {color_str}, line_width={line_width}, is_fill={is_fill})')
            else:
                # Draw a smooth path
                path_count += 1
                code_lines.append(f'    # Drawing smooth path {path_count}: {contour["type"]} with color {color_str}')
                code_lines.append(f'    path_{path_count} = {contour["path"]}')
                code_lines.append(f'    draw_smooth_path(path_{path_count}, {color_str}, line_width={line_width}, is_fill={is_fill})')

            code_lines.append('')

        # Add final screen update
        code_lines.append('    # Update screen to show the complete drawing')
        code_lines.append('    screen.update()')
        code_lines.append(f'    print(f"Drew {circle_count} circles and {path_count} smooth paths!")')
        code_lines.append('    print("Improved drawing complete!")')
        code_lines.append('')
        code_lines.append('')

        # Add entry point
        code_lines.append('if __name__ == "__main__":')
        code_lines.append('    main()')
        code_lines.append('    turtle.done()')

        # Write code to file
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(code_lines))

        print(f"Improved turtle drawing script generated: {output_path}")

    def convert_image_to_turtle_improved(self, input_path, output_path, n_colors=16):
        """
        Main conversion method with improved shape detection and smooth curves.

        Args:
            input_path (str): Path to input image
            output_path (str): Path for output turtle script
            n_colors (int): Number of colors for quantization
        """
        try:
            print(f"Starting improved conversion: {input_path} -> {output_path}")
            print(f"Using {n_colors} colors for quantization")

            # Load and preprocess image
            image = self.load_and_preprocess_image(input_path)

            # Quantize colors
            quantized_image, dominant_colors = self.quantize_colors(image, n_colors)

            # Extract and improve contours
            contour_data = self.extract_contours_improved(quantized_image, dominant_colors)

            # Generate improved turtle code
            self.generate_improved_turtle_code(contour_data, output_path)

            print(f"Improved conversion completed successfully!")
            print(f"Generated script: {output_path}")
            print(f"Run 'python {output_path}' to see the improved drawing.")

        except Exception as e:
            print(f"Error during improved conversion: {str(e)}")
            sys.exit(1)


def main():
    """Main entry point for the improved command-line interface."""
    parser = argparse.ArgumentParser(
        description='Improved converter for raster images to Turtle drawing scripts',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  python converter_improved.py --input image.jpg --output drawing_improved.py
  python converter_improved.py --input cartoon.png --output art_improved.py --colors 32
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

    # Create improved converter and run conversion
    converter = ImprovedImageToTurtleConverter(target_width=args.width)
    converter.convert_image_to_turtle_improved(args.input, args.output, args.colors)


if __name__ == "__main__":
    main()