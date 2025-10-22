import argparse
import cv2
import numpy as np
from sklearn.cluster import KMeans
import os
import sys

class FinalImageToTurtleConverterV6:
    """
    V6: The Restoration. Uses a professional stylization workflow with Guided Filtering
    to smooth gradients while preserving essential edges, and separates fill/stroke
    extraction for a clean, artistic result.
    """

    def __init__(self, target_width=600):
        self.target_width = target_width
        self.original_image = None
        self.edge_map = None

    def load_and_preprocess_image(self, image_path):
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")

        image = cv2.imread(image_path)
        if image is None: raise ValueError(f"Cannot read image file: {image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        height, width = image.shape[:2]
        aspect_ratio = height / width
        target_height = int(self.target_width * aspect_ratio)

        self.original_image = cv2.resize(image, (self.target_width, target_height), interpolation=cv2.INTER_AREA)
        
        print(f"Image loaded and preprocessed to {self.target_width}x{target_height}")
        return self.original_image

    def create_edge_map(self):
        print("Creating edge map for stroke extraction...")
        gray_image = cv2.cvtColor(self.original_image, cv2.COLOR_RGB2GRAY)
        median_intensity = np.median(gray_image)
        lower_threshold = int(max(0, 0.5 * median_intensity))
        upper_threshold = int(min(255, 1.5 * median_intensity))
        self.edge_map = cv2.Canny(gray_image, lower_threshold, upper_threshold)
        print("Edge map created.")

    def stylize_with_guided_filter(self, image, n_colors=32):
        print("Quantizing colors and applying guided filter for stylization...")
        # 1. Quantize colors
        pixels = image.reshape(-1, 3)
        kmeans = KMeans(n_clusters=n_colors, random_state=42, n_init=10)
        kmeans.fit(pixels)
        dominant_colors = kmeans.cluster_centers_.astype(np.uint8)
        labels = kmeans.labels_.reshape(image.shape[:2])
        quantized_image = dominant_colors[labels]

        # 2. Apply Guided Filter
        # The original image will "guide" the smoothing of the quantized image.
        # This smooths within regions without blurring over important edges.
        stylized_image = cv2.ximgproc.guidedFilter(
            guide=self.original_image, 
            src=quantized_image, 
            radius=5, 
            eps=1000, 
            dDepth=-1
        )
        
        # 3. Re-quantize the smoothed image to snap colors back to the palette
        pixels = stylized_image.reshape(-1, 3)
        kmeans = KMeans(n_clusters=n_colors, random_state=42, n_init=10)
        kmeans.fit(pixels)
        final_colors = kmeans.cluster_centers_.astype(np.uint8)
        final_labels = kmeans.labels_.reshape(image.shape[:2])
        final_image = final_colors[final_labels]

        print("Stylization complete.")
        return final_image, final_colors

    def extract_contours(self, stylized_image, all_colors):
        print("Extracting final fill and stroke contours...")
        height, width = stylized_image.shape[:2]
        all_contours_data = []

        # --- 1. Extract Fill Contours ---
        unique_colors = np.unique(stylized_image.reshape(-1, 3), axis=0)
        for color in unique_colors:
            mask = cv2.inRange(stylized_image, color, color)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                if cv2.contourArea(contour) < 20: continue
                path = cv2.approxPolyDP(contour, 1.0, True).reshape(-1, 2).tolist()
                all_contours_data.append({
                    'type': 'fill', 'path': path, 'color': tuple(color), 'area': cv2.contourArea(contour)
                })

        # --- 2. Extract Stroke Contours ---
        # Find the darkest color from the palette to use for strokes
        stroke_color = min(all_colors, key=lambda c: np.mean(c))
        
        stroke_contours, _ = cv2.findContours(self.edge_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in stroke_contours:
            if cv2.arcLength(contour, True) < 10: continue # Filter by length for strokes
            path = cv2.approxPolyDP(contour, 0.8, True).reshape(-1, 2).tolist()
            all_contours_data.append({
                'type': 'stroke', 'path': path, 'color': tuple(stroke_color), 'area': cv2.contourArea(contour)
            })

        # Sort for drawing: fills then strokes, larger fills first
        all_contours_data.sort(key=lambda c: (0 if c['type'] == 'fill' else 1, -c['area']))
        
        print(f"Finalized to {len(all_contours_data)} contours.")
        return all_contours_data

    def generate_turtle_code(self, contour_data, output_path):
        height, width = self.original_image.shape[:2]
        
        code_template = f"""#!/usr/bin/env python3
import turtle

screen = turtle.Screen()
screen.setup({width}, {height})
screen.title('Final Turtle Drawing V6')
screen.tracer(0, 0)
t = turtle.Turtle()
t.speed(0)
t.hideturtle()

def draw_fill(path, color):
    if not path: return
    t.penup()
    t.goto(path[0])
    t.pendown()
    t.pencolor(color)
    t.fillcolor(color)
    t.begin_fill()
    for point in path[1:]:
        t.goto(point)
    t.goto(path[0])
    t.end_fill()

def draw_stroke(path, color):
    if not path or len(path) < 2: return
    t.penup()
    t.goto(path[0])
    t.pendown()
    t.pencolor(color)
    t.width(1.5) # Finer stroke
    for point in path[1:]:
        t.goto(point)

print('Starting drawing...')
"""
        drawing_commands = []
        for contour in contour_data:
            turtle_path = [[int(p[0] - width/2), int(height/2 - p[1])] for p in contour['path']]
            path_str = str(turtle_path)
            color = contour['color']
            color_str = f"({color[0]/255.0:.3f}, {color[1]/255.0:.3f}, {color[2]/255.0:.3f})"
            
            if contour['type'] == 'fill':
                drawing_commands.append(f"draw_fill({path_str}, {color_str})")
            else:
                drawing_commands.append(f"draw_stroke({path_str}, {color_str})")

        final_code = code_template + "\n".join(drawing_commands) + "\nscreen.update()\nprint('Drawing complete!')\nturtle.done()"
        
        with open(output_path, 'w', encoding='utf-8') as f: f.write(final_code)
        print(f"Final turtle script generated: {output_path}")

    def convert(self, input_path, output_path, n_colors=32):
        try:
            image = self.load_and_preprocess_image(input_path)
            self.create_edge_map()
            stylized_image, final_colors = self.stylize_with_guided_filter(image, n_colors)
            contour_data = self.extract_contours(stylized_image, final_colors.tolist())
            self.generate_turtle_code(contour_data, output_path)
            print(f"\nConversion successful!")
        except Exception as e:
            print(f"An error occurred: {e}", file=sys.stderr)
            sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description='Final Image to Turtle Drawing Converter V6')
    parser.add_argument('-i', '--input', required=True, help='Input image path')
    parser.add_argument('-o', '--output', required=True, help='Output Python script path')
    parser.add_argument('-c', '--colors', type=int, default=32, help='Number of colors (default: 32)')
    parser.add_argument('-w', '--width', type=int, default=600, help='Processing width (default: 600)')
    args = parser.parse_args()

    converter = FinalImageToTurtleConverterV6()
    converter.convert(args.input, args.output, args.colors)

if __name__ == "__main__":
    main()

