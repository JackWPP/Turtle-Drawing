# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is an **Image-to-Turtle Drawing Converter** that transforms raster images (JPG, PNG) into executable Python scripts using only the turtle library. The application processes images to extract contours and colors, then generates optimized turtle drawing commands that recreate the original image.

**Target Use Cases**: Cartoons, anime, logos, and images with clear contours and distinct colors
**Not Suitable For**: Photographs, realistic paintings, or images with complex gradients

## Technical Architecture

### Core Components
- **`converter.py`** - Main application handling image processing and code generation
- **Image Processing Pipeline**: OpenCV-based contour detection and color quantization
- **Code Generation**: Translates vector paths to optimized turtle drawing commands

### Key Dependencies
- `opencv-python` - Image reading, color space conversion, contour detection
- `numpy` - Array operations and OpenCV backbone
- `scikit-learn` - K-Means clustering for color quantization
- `turtle` - Python standard library for drawing (output target)

## Development Commands

### Environment Setup
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install opencv-python numpy scikit-learn
```

### Running the Application
```bash
python converter.py --input image.jpg --output drawing.py --colors 16
```

### Testing Generated Scripts
```bash
python drawing.py
```

## Implementation Guidelines

### Image Processing Pipeline
1. **Preprocessing**: Resize images to standard width (500px recommended) for performance
2. **Color Quantization**: Use K-Means clustering to reduce colors to user-specified N (typically 16-32)
3. **Contour Extraction**: Create binary masks for each color, detect boundaries using `cv2.findContours()`
4. **Path Simplification**: Apply `cv2.approxPolyDP()` (Ramer-Douglas-Peucker) to smooth paths
5. **Coordinate Conversion**: Transform from OpenCV coordinates (top-left origin) to turtle coordinates (center origin)

### Code Generation Strategy
1. **Performance Optimization**: Generated scripts use `screen.tracer(0, 0)` for instant rendering
2. **Layer Ordering**: Fill areas first, then stroke outlines for proper visual hierarchy
3. **Color Handling**: Convert RGB to turtle-compatible color formats
4. **Path Commands**: Generate efficient `t.goto(x, y)` sequences with proper pen up/down management

### Data Structures
- **Path Data**: `{'color': RGB, 'path': [[x1,y1], [x2,y2], ...], 'type': 'fill'|'stroke', 'layer_order': int}`
- **Coordinate System**: Convert OpenCV `(x, y)` to turtle `(x - width/2, height/2 - y)`

## Key Implementation Details

### Performance Critical Code
```python
# Generated script must include these optimizations
screen.tracer(0, 0)  # Disable animation
t.speed(0)           # Maximum drawing speed
screen.update()      # Single refresh at the end
```

### Contour Hierarchy Handling
- Use `cv2.findContours()` hierarchy parameter to distinguish outer boundaries from inner holes
- Process contours in correct order to ensure proper fill/stroke relationships

### Error Handling
- Validate input image formats and file accessibility
- Handle edge cases: empty images, single-color images, very small contours
- Ensure generated scripts are syntactically correct and executable

## Development Notes

- Focus on clear, well-documented code that separates image processing concerns from code generation
- Maintain modular design for easy testing of individual pipeline stages
- Generated turtle scripts should be self-contained and instantly executable without external dependencies