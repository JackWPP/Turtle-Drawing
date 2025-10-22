#!/usr/bin/env python3
"""
Enhanced Image to Turtle Drawing Converter

This program focuses on high-quality edge detection and smooth curve rendering
for irregular shapes while maintaining geometric shape accuracy.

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
from scipy import ndimage
from scipy.interpolate import splprep, splev


class EnhancedImageToTurtleConverter:
    """Enhanced converter with superior edge quality and irregular shape handling."""

    def __init__(self, target_width=500):
        """
        Initialize the enhanced converter.

        Args:
            target_width (int): Target width for image processing (default: 500)
        """
        self.target_width = target_width
        self.processed_data = []

    def load_and_preprocess_image(self, image_path):
        """
        Load and preprocess the input image with enhanced preprocessing.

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

        # Apply bilateral filter for edge preservation while smoothing
        image = cv2.bilateralFilter(image, 9, 75, 75)

        # Calculate new height maintaining aspect ratio
        height, width = image.shape[:2]
        aspect_ratio = height / width
        target_height = int(self.target_width * aspect_ratio)

        # Resize image with INTER_AREA for better quality
        resized_image = cv2.resize(image, (self.target_width, target_height), interpolation=cv2.INTER_AREA)

        print(f"Image loaded: {width}x{height} -> resized to {self.target_width}x{target_height}")
        return resized_image

    def quantize_colors(self, image, n_colors=16):
        """
        Reduce image colors using K-Means clustering with enhanced processing.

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

        # Apply morphological operations to clean up noise
        kernel = np.ones((3,3), np.uint8)
        quantized_image_uint8 = quantized_image.astype(np.uint8)
        for i in range(quantized_image_uint8.shape[2]):
            quantized_image_uint8[:,:,i] = cv2.morphologyEx(quantized_image_uint8[:,:,i], cv2.MORPH_CLOSE, kernel)
        quantized_image = quantized_image_uint8

        print(f"Colors quantized from {len(np.unique(pixels.reshape(-1, 3), axis=0))} to {n_colors}")
        return quantized_image, dominant_colors

    def enhance_edges(self, mask):
        """
        Apply light edge enhancement to preserve detail.

        Args:
            mask (numpy.ndarray): Binary mask

        Returns:
            numpy.ndarray: Enhanced mask
        """
        # Very light enhancement to preserve as much detail as possible
        kernel = np.ones((2,2), np.uint8)
        enhanced_mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # Optional: add slight opening to remove tiny noise
        enhanced_mask = cv2.morphologyEx(enhanced_mask, cv2.MORPH_OPEN, kernel)

        return enhanced_mask

    def smooth_contour_advanced(self, contour, smoothing_factor=0.1):
        """
        Apply advanced smoothing to contour using spline interpolation.

        Args:
            contour: OpenCV contour points
            smoothing_factor: Smoothing intensity (0-1)

        Returns:
            list: Smoothed contour points
        """
        if len(contour) < 4:
            # For very small contours, just return the points
            return [point[0].tolist() for point in contour]

        # Extract points
        points = np.array([point[0] for point in contour], dtype=np.float64)

        # Close the contour if it's not closed
        if not np.allclose(points[0], points[-1]):
            points = np.vstack([points, points[0]])

        try:
            # Use spline interpolation for smooth curves
            tck, u = splprep([points[:, 0], points[:, 1]], s=smoothing_factor * len(points), per=1)

            # Generate more points for smoother curve
            u_new = np.linspace(0, 1, max(len(points) * 2, 20))
            x_new, y_new = splev(u_new, tck)

            # Convert back to integer coordinates
            smoothed_points = [[int(x), int(y)] for x, y in zip(x_new, y_new)]

            # Remove the last point if it's a duplicate of the first
            if len(smoothed_points) > 1 and smoothed_points[0] == smoothed_points[-1]:
                smoothed_points = smoothed_points[:-1]

            return smoothed_points

        except:
            # Fallback to original points if spline fails
            return [point[0].tolist() for point in contour]

    def adaptive_contour_simplification(self, contour):
        """
        Adaptively simplify contour based on its complexity.

        Args:
            contour: OpenCV contour points

        Returns:
            numpy.ndarray: Simplified contour
        """
        # Calculate contour perimeter and area
        perimeter = cv2.arcLength(contour, True)
        area = cv2.contourArea(contour)

        # Adaptive epsilon based on contour characteristics
        if area > 10000:  # Large contours
            epsilon = 0.008 * perimeter
        elif area > 1000:  # Medium contours
            epsilon = 0.012 * perimeter
        else:  # Small contours
            epsilon = 0.02 * perimeter

        # Apply adaptive simplification
        simplified = cv2.approxPolyDP(contour, epsilon, True)

        # Ensure we don't oversimplify
        if len(simplified) < 3 and len(contour) >= 3:
            # Fallback to a minimum set of points
            epsilon = 0.05 * perimeter
            simplified = cv2.approxPolyDP(contour, epsilon, True)

        return simplified

    def detect_shape_improved(self, contour):
        """
        Improved shape detection with better accuracy.

        Args:
            contour: OpenCV contour points

        Returns:
            dict: Shape information
        """
        if len(contour) < 3:
            return {'type': 'point', 'data': None}

        # Calculate basic properties
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)

        if perimeter == 0:
            return {'type': 'point', 'data': None}

        # Calculate circularity
        circularity = 4 * math.pi * area / (perimeter * perimeter)

        # Detect circle
        if circularity > 0.75:  # More lenient threshold
            (center_x, center_y), radius = cv2.minEnclosingCircle(contour.astype(np.float32))
            if radius > 5:
                return {
                    'type': 'circle',
                    'data': {
                        'center': [int(center_x), int(center_y)],
                        'radius': int(radius)
                    }
                }

        # Approximate polygon
        epsilon = 0.02 * perimeter
        approx = cv2.approxPolyDP(contour, epsilon, True)

        # Detect rectangle/square
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return {
                'type': 'rectangle',
                'data': {
                    'corners': approx.reshape(-1, 2).tolist()
                }
            }

        # Detect triangle
        if len(approx) == 3:
            return {
                'type': 'triangle',
                'data': {
                    'corners': approx.reshape(-1, 2).tolist()
                }
            }

        # For other shapes, return as polygon
        return {
            'type': 'polygon',
            'data': {
                'points': [point[0].tolist() for point in contour]
            }
        }

    def extract_enhanced_contours(self, quantized_image, dominant_colors):
        """
        Extract contours with enhanced quality processing.

        Args:
            quantized_image (numpy.ndarray): Color-quantized image
            dominant_colors (numpy.ndarray): Array of dominant RGB colors

        Returns:
            list: List of enhanced contour data dictionaries
        """
        height, width = quantized_image.shape[:2]
        contour_data = []

        # Process each dominant color
        for i, color in enumerate(dominant_colors):
            # Create enhanced mask for this color
            mask = np.all(quantized_image == color, axis=2).astype(np.uint8) * 255

            # Enhance edges
            enhanced_mask = self.enhance_edges(mask)

            # Find contours with better hierarchy
            contours, hierarchy = cv2.findContours(enhanced_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)

            if hierarchy is None:
                continue

            hierarchy = hierarchy[0]

            # Process each contour
            for j, contour in enumerate(contours):
                # Skip very small contours - reduced threshold to preserve more detail
                if cv2.contourArea(contour) < 5:
                    continue

                # Detect shape type
                shape_info = self.detect_shape_improved(contour)

                # Determine if this is a fill or stroke - REVERTED to balanced version logic
                color_brightness = np.sum(color)
                is_stroke = color_brightness < 150  # Dark colors are typically strokes
                contour_type = 'stroke' if is_stroke else 'fill'

                # Determine layer order
                layer_order = i if is_stroke else i + len(dominant_colors)

                # Process contour based on shape type
                processed_points = []

                if shape_info['type'] == 'circle':
                    # Keep circle data as-is
                    center = shape_info['data']['center']
                    processed_points = None  # Will use shape_data directly

                elif shape_info['type'] in ['rectangle', 'triangle']:
                    # Keep corners as-is for geometric shapes
                    corners = shape_info['data']['corners']
                    processed_points = None  # Will use shape_data directly

                else:
                    # Apply advanced processing for irregular shapes
                    simplified_contour = self.adaptive_contour_simplification(contour)

                    if len(simplified_contour) >= 3:
                        # Apply smoothing for better curves
                        if shape_info['type'] == 'polygon' and len(simplified_contour) > 6:
                            # Use advanced smoothing for complex polygons
                            processed_points = self.smooth_contour_advanced(simplified_contour, 0.5)
                        else:
                            # Use simple smoothing for simpler shapes
                            processed_points = [point[0].tolist() for point in simplified_contour]

                # Convert coordinates to turtle system
                if processed_points:
                    turtle_points = []
                    for point in processed_points:
                        x, y = point
                        turtle_x = int(x - width // 2)
                        turtle_y = int(height // 2 - y)
                        turtle_points.append([turtle_x, turtle_y])
                    processed_points = turtle_points

                contour_info = {
                    'color': tuple(int(c) for c in color),
                    'type': contour_type,
                    'layer_order': layer_order,
                    'shape_type': shape_info['type'],
                    'shape_data': shape_info['data'],
                    'path': processed_points,
                    'hierarchy': hierarchy[j].tolist() if j < len(hierarchy) else [0, 0, 0, 0]
                }

                # Convert shape data coordinates to turtle system
                if shape_info['type'] == 'circle' and shape_info['data']:
                    center = shape_info['data']['center']
                    contour_info['shape_data'] = {
                        'center': [center[0] - width // 2, height // 2 - center[1]],
                        'radius': shape_info['data']['radius']
                    }
                elif shape_info['type'] in ['rectangle', 'triangle'] and shape_info['data']:
                    corners = shape_info['data']['corners']
                    turtle_corners = []
                    for corner in corners:
                        x, y = corner
                        turtle_corners.append([x - width // 2, height // 2 - y])
                    contour_info['shape_data'] = {'corners': turtle_corners}

                contour_data.append(contour_info)

        # Sort by layer order
        contour_data.sort(key=lambda x: x['layer_order'])

        print(f"Extracted {len(contour_data)} enhanced contours from {len(dominant_colors)} color regions")
        return contour_data

    def generate_enhanced_turtle_code(self, contour_data, output_path):
        """
        Generate enhanced turtle drawing code with superior rendering.

        Args:
            contour_data (list): List of contour data dictionaries
            output_path (str): Path for the output Python script
        """
        code_lines = []

        # Add header
        code_lines.append('#!/usr/bin/env python3')
        code_lines.append('"""')
        code_lines.append('Enhanced Turtle Drawing Script - Superior Edge Quality')
        code_lines.append(f'Generated by Enhanced Image to Turtle Converter')
        code_lines.append('"""')
        code_lines.append('')
        code_lines.append('import turtle')
        code_lines.append('')

        # Add setup code
        code_lines.append('# Enhanced turtle setup')
        code_lines.append('t = turtle.Turtle()')
        code_lines.append('screen = turtle.Screen()')
        code_lines.append('screen.title("Enhanced Drawing - Superior Quality")')
        code_lines.append(f'screen.setup(width={self.target_width}, height={self.target_width})')
        code_lines.append('screen.tracer(0, 0)  # Disable animation for instant rendering')
        code_lines.append('t.speed(0)  # Maximum drawing speed')
        code_lines.append('t.hideturtle()  # Hide turtle cursor')
        code_lines.append('t.pensize(2)  # Default pen size for smoother lines')
        code_lines.append('')

        # Enhanced drawing functions
        code_lines.append('# Enhanced drawing functions')
        code_lines.append('def draw_smooth_circle(center_x, center_y, radius, color, line_width=2, is_fill=False):')
        code_lines.append('    """Draw a smooth circle with enhanced quality."""')
        code_lines.append('    if radius <= 0:')
        code_lines.append('        return')
        code_lines.append('    ')
        code_lines.append('    rgb_color = tuple(c/255.0 for c in color)')
        code_lines.append('    t.pencolor(rgb_color)')
        code_lines.append('    if is_fill:')
        code_lines.append('        t.fillcolor(rgb_color)')
        code_lines.append('    ')
        code_lines.append('    t.width(line_width)')
        code_lines.append('    ')
        code_lines.append('    t.penup()')
        code_lines.append('    t.goto(center_x, center_y - radius)')
        code_lines.append('    t.pendown()')
        code_lines.append('    ')
        code_lines.append('    if is_fill:')
        code_lines.append('        t.begin_fill()')
        code_lines.append('    t.circle(radius)')
        code_lines.append('    if is_fill:')
        code_lines.append('        t.end_fill()')
        code_lines.append('    ')
        code_lines.append('    t.penup()')
        code_lines.append('')

        code_lines.append('def draw_smooth_polygon(points, color, line_width=2, is_fill=False):')
        code_lines.append('    """Draw a smooth polygon with enhanced edge quality."""')
        code_lines.append('    if not points or len(points) < 2:')
        code_lines.append('        return')
        code_lines.append('    ')
        code_lines.append('    rgb_color = tuple(c/255.0 for c in color)')
        code_lines.append('    t.pencolor(rgb_color)')
        code_lines.append('    if is_fill:')
        code_lines.append('        t.fillcolor(rgb_color)')
        code_lines.append('    ')
        code_lines.append('    t.width(line_width)')
        code_lines.append('    ')
        code_lines.append('    t.penup()')
        code_lines.append('    t.goto(points[0][0], points[0][1])')
        code_lines.append('    t.pendown()')
        code_lines.append('    ')
        code_lines.append('    if is_fill:')
        code_lines.append('        t.begin_fill()')
        code_lines.append('    ')
        code_lines.append('    # Draw smooth polygon')
        code_lines.append('    for point in points[1:]:')
        code_lines.append('        t.goto(point[0], point[1])')
        code_lines.append('    ')
        code_lines.append('    # Close the polygon')
        code_lines.append('    if len(points) > 2:')
        code_lines.append('        t.goto(points[0][0], points[0][1])')
        code_lines.append('    ')
        code_lines.append('    if is_fill:')
        code_lines.append('        t.end_fill()')
        code_lines.append('    ')
        code_lines.append('    t.penup()')
        code_lines.append('')
        code_lines.append('')

        # Main drawing code
        code_lines.append('# Enhanced main drawing code')
        code_lines.append('def main():')
        code_lines.append('    """Main enhanced drawing function."""')
        code_lines.append('    print("Starting enhanced drawing with superior edge quality...")')
        code_lines.append('    ')

        # Count different shape types
        shape_counts = {'circle': 0, 'rectangle': 0, 'triangle': 0, 'polygon': 0}

        # Generate drawing commands
        for i, contour in enumerate(contour_data):
            color_str = contour['color']
            is_fill = contour['type'] == 'fill'
            line_width = 3 if not is_fill else 2
            shape_type = contour['shape_type']

            shape_counts[shape_type] += 1
            shape_number = shape_counts[shape_type]

            if shape_type == 'circle' and contour['shape_data']:
                # Draw circle
                center = contour['shape_data']['center']
                radius = contour['shape_data']['radius']
                code_lines.append(f'    # Drawing enhanced circle {shape_number}')
                code_lines.append(f'    draw_smooth_circle({center[0]}, {center[1]}, {radius}, {color_str}, line_width={line_width}, is_fill={is_fill})')

            elif shape_type in ['rectangle', 'triangle'] and contour['shape_data']:
                # Draw geometric shapes
                corners = contour['shape_data']['corners']
                code_lines.append(f'    # Drawing enhanced {shape_type} {shape_number}')
                code_lines.append(f'    corners_{shape_number} = {corners}')
                code_lines.append(f'    draw_smooth_polygon(corners_{shape_number}, {color_str}, line_width={line_width}, is_fill={is_fill})')

            elif shape_type == 'polygon' and contour['path']:
                # Draw smooth polygon
                path = contour['path']
                code_lines.append(f'    # Drawing enhanced polygon {shape_number}')
                code_lines.append(f'    polygon_{shape_number} = {path}')
                code_lines.append(f'    draw_smooth_polygon(polygon_{shape_number}, {color_str}, line_width={line_width}, is_fill={is_fill})')

            code_lines.append('')

        # Final update
        code_lines.append('    # Update screen with enhanced drawing')
        code_lines.append('    screen.update()')
        code_lines.append(f'    print(f"Enhanced drawing complete! Circles: {shape_counts["circle"]}, Rectangles: {shape_counts["rectangle"]}, Triangles: {shape_counts["triangle"]}, Polygons: {shape_counts["polygon"]}")')
        code_lines.append('')
        code_lines.append('')

        # Entry point
        code_lines.append('if __name__ == "__main__":')
        code_lines.append('    main()')
        code_lines.append('    turtle.done()')

        # Write code to file
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(code_lines))

        print(f"Enhanced turtle drawing script generated: {output_path}")

    def convert_image_to_turtle_enhanced(self, input_path, output_path, n_colors=16):
        """
        Main conversion method with enhanced processing.

        Args:
            input_path (str): Path to input image
            output_path (str): Path for output turtle script
            n_colors (int): Number of colors for quantization
        """
        try:
            print(f"Starting enhanced conversion: {input_path} -> {output_path}")
            print(f"Using enhanced processing with {n_colors} colors")

            # Load and preprocess image
            image = self.load_and_preprocess_image(input_path)

            # Quantize colors
            quantized_image, dominant_colors = self.quantize_colors(image, n_colors)

            # Extract enhanced contours
            contour_data = self.extract_enhanced_contours(quantized_image, dominant_colors)

            # Generate enhanced turtle code
            self.generate_enhanced_turtle_code(contour_data, output_path)

            print(f"Enhanced conversion completed successfully!")
            print(f"Generated enhanced script: {output_path}")
            print(f"Run 'python {output_path}' to see the superior quality drawing.")

        except Exception as e:
            print(f"Error during enhanced conversion: {str(e)}")
            sys.exit(1)


def main():
    """Main entry point for the enhanced converter."""
    parser = argparse.ArgumentParser(
        description='Enhanced converter for superior edge quality and irregular shapes',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  python converter_enhanced.py --input image.jpg --output drawing_enhanced.py
  python converter_enhanced.py --input complex.png --output art_enhanced.py --colors 24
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

    # Create enhanced converter and run conversion
    converter = EnhancedImageToTurtleConverter(target_width=args.width)
    converter.convert_image_to_turtle_enhanced(args.input, args.output, args.colors)


if __name__ == "__main__":
    main()