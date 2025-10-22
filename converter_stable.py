#!/usr/bin/env python3
"""
Stable Image to Turtle Drawing Converter

This version combines the best of balanced and enhanced approaches
to ensure reliable generation with proper contour lines.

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


class StableImageToTurtleConverter:
    """Stable converter with reliable contour line generation."""

    def __init__(self, target_width=500):
        """
        Initialize the stable converter.

        Args:
            target_width (int): Target width for image processing (default: 500)
        """
        self.target_width = target_width
        self.processed_data = []

    def load_and_preprocess_image(self, image_path):
        """
        Load and preprocess the input image with stable processing.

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

        # Resize image with good quality
        resized_image = cv2.resize(image, (self.target_width, target_height), interpolation=cv2.INTER_AREA)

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

    def enhance_edges_stable(self, mask):
        """
        Apply stable edge enhancement that preserves details.

        Args:
            mask (numpy.ndarray): Binary mask

        Returns:
            numpy.ndarray: Enhanced mask
        """
        # Light morphological operations to clean up noise while preserving detail
        kernel = np.ones((2,2), np.uint8)

        # Close small gaps
        enhanced_mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # Remove tiny noise
        enhanced_mask = cv2.morphologyEx(enhanced_mask, cv2.MORPH_OPEN, kernel)

        return enhanced_mask

    def detect_circle_stable(self, contour):
        """
        Detect if a contour represents a circle with stable criteria.

        Args:
            contour: OpenCV contour points

        Returns:
            tuple: (is_circle, center, radius) or (False, None, None)
        """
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

        # Stable criteria for circle detection
        is_circle = 0.6 < area_ratio < 1.4

        # Additional check: verify circularity using perimeter
        if is_circle:
            perimeter = cv2.arcLength(contour, True)
            if perimeter > 0:
                circularity = 4 * math.pi * contour_area / (perimeter * perimeter)
                if circularity > 0.5:
                    return True, (int(center_x), int(center_y)), int(radius)

        return False, None, None

    def detect_rectangle_stable(self, contour):
        """
        Detect if a contour represents a rectangle with stable criteria.

        Args:
            contour: OpenCV contour points

        Returns:
            tuple: (is_rectangle, corners) or (False, None)
        """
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

    def detect_triangle_stable(self, contour):
        """
        Detect if a contour represents a triangle with stable criteria.

        Args:
            contour: OpenCV contour points

        Returns:
            tuple: (is_triangle, corners) or (False, None)
        """
        if len(contour) < 3:
            return False, None

        # Approximate contour to polygon
        epsilon = 0.03 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)

        # Check if it has 3 corners
        if len(approx) == 3:
            return True, approx.reshape(-1, 2).tolist()

        return False, None

    def smooth_contour_light(self, contour):
        """
        Apply light smoothing to preserve detail while removing noise.

        Args:
            contour: OpenCV contour points

        Returns:
            list: Lightly smoothed contour points
        """
        if len(contour) < 4:
            return [point[0].tolist() for point in contour]

        # For stable processing, use simple approximation without aggressive smoothing
        epsilon = 0.008 * cv2.arcLength(contour, True)  # Very light approximation
        simplified = cv2.approxPolyDP(contour, epsilon, True)

        return [point[0].tolist() for point in simplified]

    def smart_contour_processing_stable(self, contour, height, width):
        """
        Stable contour processing that preserves details.

        Args:
            contour: OpenCV contour points
            height, width: Image dimensions

        Returns:
            dict: Processed contour information
        """
        result = {
            'shape_type': 'polygon',
            'path': [],
            'shape_data': None
        }

        # Detect circle
        is_circle, center, radius = self.detect_circle_stable(contour)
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
        is_rect, corners = self.detect_rectangle_stable(contour)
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
        is_triangle, corners = self.detect_triangle_stable(contour)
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

        # For other shapes, use light smoothing
        path_points = []
        smoothed_points = self.smooth_contour_light(contour)

        for point in smoothed_points:
            x, y = point
            turtle_x = int(x - width // 2)
            turtle_y = int(height // 2 - y)
            path_points.append([turtle_x, turtle_y])

        result['path'] = path_points
        return result

    def extract_stable_contours(self, quantized_image, dominant_colors):
        """
        Extract contours with stable processing and reliable stroke detection.

        Args:
            quantized_image (numpy.ndarray): Color-quantized image
            dominant_colors (numpy.ndarray): Array of dominant RGB colors

        Returns:
            list: List of stable contour data dictionaries
        """
        height, width = quantized_image.shape[:2]
        contour_data = []

        # Process each dominant color
        for i, color in enumerate(dominant_colors):
            # Create mask for this color
            mask = np.all(quantized_image == color, axis=2).astype(np.uint8) * 255

            # Apply stable edge enhancement
            enhanced_mask = self.enhance_edges_stable(mask)

            # Find contours
            contours, hierarchy = cv2.findContours(enhanced_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

            if hierarchy is None:
                continue

            hierarchy = hierarchy[0]

            # Process each contour
            for j, contour in enumerate(contours):
                # Skip very small contours but keep reasonable detail
                if cv2.contourArea(contour) < 8:
                    continue

                # **STABLE COLOR CLASSIFICATION** - Using balanced version logic
                color_brightness = np.sum(color)
                is_stroke = color_brightness < 150  # Dark colors are typically strokes
                contour_type = 'stroke' if is_stroke else 'fill'

                # **STABLE LAYER ORDER** - Fills first, then strokes on top
                layer_order = i if is_stroke else i + len(dominant_colors)

                # Stable contour processing
                processed = self.smart_contour_processing_stable(contour, height, width)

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

        # Sort by layer order to ensure proper rendering
        contour_data.sort(key=lambda x: x['layer_order'])

        print(f"Extracted {len(contour_data)} stable contours from {len(dominant_colors)} color regions")
        return contour_data

    def generate_stable_turtle_code(self, contour_data, output_path):
        """
        Generate stable turtle drawing code with reliable contour lines.

        Args:
            contour_data (list): List of contour data dictionaries
            output_path (str): Path for the output Python script
        """
        code_lines = []

        # Add header
        code_lines.append('#!/usr/bin/env python3')
        code_lines.append('"""')
        code_lines.append('Stable Turtle Drawing Script - Reliable Contour Lines')
        code_lines.append(f'Generated by Stable Image to Turtle Converter')
        code_lines.append('"""')
        code_lines.append('')
        code_lines.append('import turtle')
        code_lines.append('')

        # Add setup code
        code_lines.append('# Stable turtle setup')
        code_lines.append('t = turtle.Turtle()')
        code_lines.append('screen = turtle.Screen()')
        code_lines.append('screen.title("Stable Drawing - Reliable Contour Lines")')
        code_lines.append(f'screen.setup(width={self.target_width}, height={self.target_width})')
        code_lines.append('screen.tracer(0, 0)  # Disable animation for instant rendering')
        code_lines.append('t.speed(0)  # Maximum drawing speed')
        code_lines.append('t.hideturtle()  # Hide turtle cursor')
        code_lines.append('')

        # Add stable drawing functions
        code_lines.append('# Stable drawing functions')
        code_lines.append('def draw_stable_circle(center_x, center_y, radius, color, line_width=1, is_fill=False):')
        code_lines.append('    """Draw a stable circle."""')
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

        code_lines.append('def draw_stable_polygon(points, color, line_width=1, is_fill=False):')
        code_lines.append('    """Draw a stable polygon."""')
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
        code_lines.append('    # Draw stable polygon')
        code_lines.append('    for point in points[1:]:')
        code_lines.append('        t.goto(point[0], point[1])')
        code_lines.append('    ')
        code_lines.append('    # Close the polygon for fills')
        code_lines.append('    if is_fill and len(points) > 2:')
        code_lines.append('        t.goto(points[0][0], points[0][1])')
        code_lines.append('    ')
        code_lines.append('    if is_fill:')
        code_lines.append('        t.end_fill()')
        code_lines.append('    ')
        code_lines.append('    t.penup()')
        code_lines.append('')
        code_lines.append('')

        # Main drawing code
        code_lines.append('# Main stable drawing code')
        code_lines.append('def main():')
        code_lines.append('    """Main stable drawing function."""')
        code_lines.append('    print("Starting stable drawing with reliable contour lines...")')
        code_lines.append('    ')

        # Count different shape types
        shape_counts = {'circle': 0, 'rectangle': 0, 'triangle': 0, 'polygon': 0}
        stroke_counts = {'circle': 0, 'rectangle': 0, 'triangle': 0, 'polygon': 0}
        fill_counts = {'circle': 0, 'rectangle': 0, 'triangle': 0, 'polygon': 0}

        # Generate drawing commands for each contour
        for i, contour in enumerate(contour_data):
            color_str = contour['color']
            is_fill = contour['type'] == 'fill'
            line_width = 3 if not is_fill else 1
            shape_type = contour['shape_type']

            shape_counts[shape_type] += 1
            if is_fill:
                fill_counts[shape_type] += 1
            else:
                stroke_counts[shape_type] += 1

            shape_number = shape_counts[shape_type]

            if shape_type == 'circle' and contour['shape_data']:
                # Draw circle
                center = contour['shape_data']['center']
                radius = contour['shape_data']['radius']
                draw_type = "filled" if is_fill else "outline"
                code_lines.append(f'    # Drawing stable circle {shape_number}: {draw_type} with color {color_str}')
                code_lines.append(f'    draw_stable_circle({center[0]}, {center[1]}, {radius}, {color_str}, line_width={line_width}, is_fill={is_fill})')

            elif shape_type in ['rectangle', 'triangle'] and contour['shape_data']:
                # Draw geometric shapes
                corners = contour['shape_data']['corners']
                draw_type = "filled" if is_fill else "outline"
                code_lines.append(f'    # Drawing stable {shape_type} {shape_number}: {draw_type} with color {color_str}')
                code_lines.append(f'    corners_{shape_number} = {corners}')
                code_lines.append(f'    draw_stable_polygon(corners_{shape_number}, {color_str}, line_width={line_width}, is_fill={is_fill})')

            elif shape_type == 'polygon' and contour['path']:
                # Draw polygon
                path = contour['path']
                draw_type = "filled" if is_fill else "outline"
                code_lines.append(f'    # Drawing stable polygon {shape_number}: {draw_type} with color {color_str}')
                code_lines.append(f'    polygon_{shape_number} = {path}')
                code_lines.append(f'    draw_stable_polygon(polygon_{shape_number}, {color_str}, line_width={line_width}, is_fill={is_fill})')

            code_lines.append('')

        # Final update
        code_lines.append('    # Update screen with stable drawing')
        code_lines.append('    screen.update()')
        code_lines.append('    print("=== STABLE DRAWING RESULTS ===")')
        code_lines.append(f'    print(f"Total shapes: {sum(shape_counts.values())} (Circles: {shape_counts["circle"]}, Rectangles: {shape_counts["rectangle"]}, Triangles: {shape_counts["triangle"]}, Polygons: {shape_counts["polygon"]})")')
        code_lines.append(f'    print(f"Fill shapes: {sum(fill_counts.values())}")')
        code_lines.append(f'    print(f"Stroke (outline) shapes: {sum(stroke_counts.values())}")')
        code_lines.append('    print("Stable drawing complete! All contour lines preserved.")')
        code_lines.append('')
        code_lines.append('')

        # Entry point
        code_lines.append('if __name__ == "__main__":')
        code_lines.append('    main()')
        code_lines.append('    turtle.done()')

        # Write code to file
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(code_lines))

        print(f"Stable turtle drawing script generated: {output_path}")

    def convert_image_to_turtle_stable(self, input_path, output_path, n_colors=16):
        """
        Main conversion method with stable processing.

        Args:
            input_path (str): Path to input image
            output_path (str): Path for output turtle script
            n_colors (int): Number of colors for quantization
        """
        try:
            print(f"Starting stable conversion: {input_path} -> {output_path}")
            print(f"Using stable processing with {n_colors} colors")

            # Load and preprocess image
            image = self.load_and_preprocess_image(input_path)

            # Quantize colors
            quantized_image, dominant_colors = self.quantize_colors(image, n_colors)

            # Extract stable contours
            contour_data = self.extract_stable_contours(quantized_image, dominant_colors)

            # Generate stable turtle code
            self.generate_stable_turtle_code(contour_data, output_path)

            print(f"Stable conversion completed successfully!")
            print(f"Generated stable script: {output_path}")
            print(f"Run 'python {output_path}' to see the reliable drawing with contour lines.")

        except Exception as e:
            print(f"Error during stable conversion: {str(e)}")
            sys.exit(1)


def main():
    """Main entry point for the stable converter."""
    parser = argparse.ArgumentParser(
        description='Stable converter for reliable contour line generation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  python converter_stable.py --input image.jpg --output drawing_stable.py
  python converter_stable.py --input complex.png --output art_stable.py --colors 16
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

    # Create stable converter and run conversion
    converter = StableImageToTurtleConverter(target_width=args.width)
    converter.convert_image_to_turtle_stable(args.input, args.output, args.colors)


if __name__ == "__main__":
    main()