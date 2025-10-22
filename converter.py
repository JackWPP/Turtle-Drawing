#!/usr/bin/env python3
"""
Image to Turtle Drawing Converter

This program converts raster images (JPG, PNG) into executable Python scripts
that use the turtle library to recreate the original image.

Author: Generated with Claude Code
Date: 2025-10-22
"""

import argparse
import cv2
import numpy as np
from sklearn.cluster import KMeans
import os
import sys


class ImageToTurtleConverter:
    """Main converter class that handles image processing and turtle code generation."""

    def __init__(self, target_width=500):
        """
        Initialize the converter.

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

    def extract_contours(self, quantized_image, dominant_colors):
        """
        Extract contours for each color region.

        Args:
            quantized_image (numpy.ndarray): Color-quantized image
            dominant_colors (numpy.ndarray): Array of dominant RGB colors

        Returns:
            list: List of contour data dictionaries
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

                # Simplify contour using Douglas-Peucker algorithm
                epsilon = 0.01 * cv2.arcLength(contour, True)
                simplified_contour = cv2.approxPolyDP(contour, epsilon, True)

                # Convert contour points to list of [x, y] coordinates
                path_points = []
                for point in simplified_contour:
                    x, y = point[0]
                    # Convert from OpenCV coordinates to Turtle coordinates
                    # OpenCV: origin at top-left, Turtle: origin at center
                    turtle_x = int(x - width // 2)
                    turtle_y = int(height // 2 - y)
                    path_points.append([turtle_x, turtle_y])

                # Determine if this is a fill or stroke
                # Black/dark colors are typically strokes, others are fills
                is_stroke = np.sum(color) < 150  # Simple heuristic for dark colors
                contour_type = 'stroke' if is_stroke else 'fill'

                # Determine layer order (fills first, strokes last)
                layer_order = i if is_stroke else i + len(dominant_colors)

                contour_info = {
                    'color': tuple(int(c) for c in color),
                    'path': path_points,
                    'type': contour_type,
                    'layer_order': layer_order,
                    'hierarchy': hierarchy[j].tolist() if j < len(hierarchy) else [0, 0, 0, 0]
                }

                contour_data.append(contour_info)

        # Sort by layer order
        contour_data.sort(key=lambda x: x['layer_order'])

        print(f"Extracted {len(contour_data)} contours from {len(dominant_colors)} color regions")
        return contour_data

    def generate_turtle_code(self, contour_data, output_path):
        """
        Generate executable turtle drawing code.

        Args:
            contour_data (list): List of contour data dictionaries
            output_path (str): Path for the output Python script
        """
        code_lines = []

        # Add header
        code_lines.append('#!/usr/bin/env python3')
        code_lines.append('"""')
        code_lines.append('Auto-generated Turtle Drawing Script')
        code_lines.append(f'Generated by Image to Turtle Converter')
        code_lines.append('"""')
        code_lines.append('')
        code_lines.append('import turtle')
        code_lines.append('')

        # Add setup code with performance optimizations
        code_lines.append('# Setup turtle with performance optimizations')
        code_lines.append('t = turtle.Turtle()')
        code_lines.append('screen = turtle.Screen()')
        code_lines.append('screen.title("Generated Drawing")')
        code_lines.append(f'screen.setup(width={self.target_width}, height={self.target_width})')
        code_lines.append('screen.tracer(0, 0)  # Disable animation for instant rendering')
        code_lines.append('t.speed(0)  # Maximum drawing speed')
        code_lines.append('t.hideturtle()  # Hide turtle cursor')
        code_lines.append('')

        # Add drawing functions
        code_lines.append('# Drawing functions')
        code_lines.append('def draw_path(path, color, line_width=1, is_fill=False):')
        code_lines.append('    """Draw a path with specified color and fill options."""')
        code_lines.append('    if not path or len(path) < 2:')
        code_lines.append('        return')
        code_lines.append('    ')
        code_lines.append('    # Set colors')
        code_lines.append('    rgb_color = tuple(c/255.0 for c in color)  # Convert RGB 0-255 to 0-1')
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
        code_lines.append('    # Draw the path')
        code_lines.append('    for x, y in path[1:]:')
        code_lines.append('        t.goto(x, y)')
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
        code_lines.append('    print("Starting drawing...")')
        code_lines.append('    ')

        # Generate drawing commands for each contour
        for i, contour in enumerate(contour_data):
            color_str = contour['color']
            is_fill = contour['type'] == 'fill'
            line_width = 3 if not is_fill else 1

            code_lines.append(f'    # Drawing contour {i+1}: {contour["type"]} with color {color_str}')
            code_lines.append(f'    path_{i+1} = {contour["path"]}')
            code_lines.append(f'    draw_path(path_{i+1}, {color_str}, line_width={line_width}, is_fill={is_fill})')
            code_lines.append('')

        # Add final screen update
        code_lines.append('    # Update screen to show the complete drawing')
        code_lines.append('    screen.update()')
        code_lines.append('    print("Drawing complete!")')
        code_lines.append('')
        code_lines.append('')

        # Add entry point
        code_lines.append('if __name__ == "__main__":')
        code_lines.append('    main()')
        code_lines.append('    turtle.done()')

        # Write code to file
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(code_lines))

        print(f"Turtle drawing script generated: {output_path}")

    def convert_image_to_turtle(self, input_path, output_path, n_colors=16):
        """
        Main conversion method that processes image and generates turtle code.

        Args:
            input_path (str): Path to input image
            output_path (str): Path for output turtle script
            n_colors (int): Number of colors for quantization
        """
        try:
            print(f"Starting conversion: {input_path} -> {output_path}")
            print(f"Using {n_colors} colors for quantization")

            # Load and preprocess image
            image = self.load_and_preprocess_image(input_path)

            # Quantize colors
            quantized_image, dominant_colors = self.quantize_colors(image, n_colors)

            # Extract contours
            contour_data = self.extract_contours(quantized_image, dominant_colors)

            # Generate turtle code
            self.generate_turtle_code(contour_data, output_path)

            print(f"Conversion completed successfully!")
            print(f"Generated script: {output_path}")
            print(f"Run 'python {output_path}' to see the drawing.")

        except Exception as e:
            print(f"Error during conversion: {str(e)}")
            sys.exit(1)


def main():
    """Main entry point for the command-line interface."""
    parser = argparse.ArgumentParser(
        description='Convert raster images to Turtle drawing scripts',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  python converter.py --input image.jpg --output drawing.py
  python converter.py --input cartoon.png --output art.py --colors 32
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

    # Create converter and run conversion
    converter = ImageToTurtleConverter(target_width=args.width)
    converter.convert_image_to_turtle(args.input, args.output, args.colors)


if __name__ == "__main__":
    main()