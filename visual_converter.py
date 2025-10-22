#!/usr/bin/env python3
"""
Visual Image to Turtle Drawing Converter (V6 Engine)

A user-friendly GUI application that provides real-time previews and parameter
tuning for the advanced image-to-turtle conversion process.

Author: Generated with Gemini
Date: 2025-10-22
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import cv2
import numpy as np
from sklearn.cluster import KMeans
import os
import sys
import threading

# --- Core Conversion Logic (from converter_final.py V6) ---

class ConversionEngine:
    """
    Contains the core image processing logic, adapted for GUI interaction.
    """
    def __init__(self):
        self.original_image = None
        self.edge_map = None

    def load_image(self, image_path, target_width):
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")

        image = cv2.imread(image_path)
        if image is None: raise ValueError(f"Cannot read image file: {image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        height, width = image.shape[:2]
        aspect_ratio = height / width
        target_height = int(target_width * aspect_ratio)

        self.original_image = cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_AREA)
        return self.original_image

    def create_edge_map(self, stroke_sensitivity):
        gray_image = cv2.cvtColor(self.original_image, cv2.COLOR_RGB2GRAY)
        median_intensity = np.median(gray_image)
        
        # Map sensitivity (1-100) to Canny thresholds
        # Lower sensitivity means higher thresholds, detecting only strong edges
        # Higher sensitivity means lower thresholds, detecting more faint edges
        sensitivity_factor = 1.0 - (stroke_sensitivity / 125.0) # Map 1-100 to 0.992-0.2
        
        lower_threshold = int(max(0, (0.66 * median_intensity) * sensitivity_factor))
        upper_threshold = int(min(255, (1.33 * median_intensity) * sensitivity_factor))
        
        self.edge_map = cv2.Canny(gray_image, lower_threshold, upper_threshold)

    def stylize(self, n_colors, smoothing, edge_fidelity):
        # 1. Quantize
        pixels = self.original_image.reshape(-1, 3)
        kmeans = KMeans(n_clusters=n_colors, random_state=42, n_init=10)
        kmeans.fit(pixels)
        dominant_colors = kmeans.cluster_centers_.astype(np.uint8)
        labels = kmeans.labels_.reshape(self.original_image.shape[:2])
        quantized_image = dominant_colors[labels]

        # 2. Guided Filter
        stylized_image = cv2.ximgproc.guidedFilter(
            guide=self.original_image, 
            src=quantized_image, 
            radius=edge_fidelity, 
            eps=smoothing, 
            dDepth=-1
        )
        
        # 3. Re-quantize to snap colors back
        pixels = stylized_image.reshape(-1, 3)
        kmeans = KMeans(n_clusters=n_colors, random_state=42, n_init=10)
        kmeans.fit(pixels)
        final_colors = kmeans.cluster_centers_.astype(np.uint8)
        final_labels = kmeans.labels_.reshape(self.original_image.shape[:2])
        final_image = final_colors[final_labels]

        return final_image, final_colors.tolist()

    def extract_contours(self, stylized_image, all_colors):
        height, width = stylized_image.shape[:2]
        all_contours_data = []

        # Fill Contours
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

        # Stroke Contours
        stroke_color = min(all_colors, key=lambda c: np.mean(c))
        stroke_contours, _ = cv2.findContours(self.edge_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in stroke_contours:
            if cv2.arcLength(contour, True) < 10: continue
            path = cv2.approxPolyDP(contour, 0.8, True).reshape(-1, 2).tolist()
            all_contours_data.append({
                'type': 'stroke', 'path': path, 'color': tuple(stroke_color), 'area': cv2.contourArea(contour)
            })

        all_contours_data.sort(key=lambda c: (0 if c['type'] == 'fill' else 1, -c['area']))
        return all_contours_data

    def generate_turtle_code(self, contour_data, width, height):
        code_template = f"""#!/usr/bin/env python3
import turtle

screen = turtle.Screen()
screen.setup({width}, {height})
screen.title('Generated Turtle Art')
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
    t.width(1.5)
    for point in path[1:]:
        t.goto(point)

print('Starting drawing...')"""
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

        return code_template + "\n".join(drawing_commands) + "\nscreen.update()\nprint('Drawing complete!')\nturtle.done()"

# --- GUI Application ---

class VisualConverterApp:
    def __init__(self, root):
        self.root = root
        self.root.title("可视化 Turtle 转换器 V6")
        self.root.geometry("1200x800")

        self.engine = ConversionEngine()
        self.input_path = ""
        self.output_path = ""
        self.preview_image = None
        self.tk_preview_image = None
        self.last_params = {}

        # --- 布局 ---
        main_frame = ttk.Frame(root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # 控制面板 (左侧)
        control_panel = ttk.Frame(main_frame, width=380)
        control_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        control_panel.pack_propagate(False)

        # 预览区 (右侧)
        self.preview_label = ttk.Label(main_frame, text="预览区域", anchor=tk.CENTER, relief="solid")
        self.preview_label.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # --- 控件 ---
        # 使用说明
        instr_frame = ttk.LabelFrame(control_panel, text="使用说明", padding="10")
        instr_frame.pack(fill=tk.X, pady=5)
        instructions = "1. 选择图片开始。\n2. 拖动滑块调整参数，松手后自动更新预览。\n3. 对预览满意后，点击“转换并保存脚本”。"
        ttk.Label(instr_frame, text=instructions, justify=tk.LEFT).pack(fill=tk.X)

        # 文件 I/O
        file_frame = ttk.LabelFrame(control_panel, text="1. 文件选择", padding="10")
        file_frame.pack(fill=tk.X, pady=5)
        
        ttk.Button(file_frame, text="选择输入图片...", command=self.select_input).pack(fill=tk.X)
        self.input_label = ttk.Label(file_frame, text="未选择文件", wraplength=350)
        self.input_label.pack(fill=tk.X, pady=5)

        # 参数
        param_frame = ttk.LabelFrame(control_panel, text="2. 参数微调", padding="10")
        param_frame.pack(fill=tk.X, pady=5)

        def create_slider(parent, text, from_, to, var, tooltip):
            frame = ttk.Frame(parent)
            frame.pack(fill=tk.X, pady=2)
            label = ttk.Label(frame, text=text)
            label.pack(side=tk.LEFT)
            # Tooltip
            ToolTip(label, text=tooltip)
            scale = ttk.Scale(frame, from_=from_, to=to, variable=var, orient=tk.HORIZONTAL)
            scale.pack(side=tk.RIGHT, expand=True, fill=tk.X)
            scale.bind("<ButtonRelease-1>", self.run_preview) # 实时预览
            return scale

        self.colors_var = tk.IntVar(value=32)
        create_slider(param_frame, "颜色数量:", 8, 64, self.colors_var, "图像最终生成的颜色总数。越多细节越丰富，但可能越繁杂。")

        self.width_var = tk.IntVar(value=600)
        create_slider(param_frame, "处理宽度:", 300, 1200, self.width_var, "处理图像时的内部宽度，影响最终输出的分辨率和细节。")

        self.smoothing_var = tk.IntVar(value=5000)
        create_slider(param_frame, "平滑强度:", 100, 10000, self.smoothing_var, "值越高，色块内部越平滑，但可能丢失纹理细节。")

        self.edge_fidelity_var = tk.IntVar(value=5)
        create_slider(param_frame, "边缘保留:", 1, 10, self.edge_fidelity_var, "值越小，越能保留精细边缘，但可能引入噪点。")
        
        self.stroke_sensitivity_var = tk.IntVar(value=50)
        create_slider(param_frame, "描边敏感度:", 1, 100, self.stroke_sensitivity_var, "值越高，越容易将模糊的边缘识别为描边线条。")

        # 操作
        action_frame = ttk.LabelFrame(control_panel, text="3. 生成", padding="10")
        action_frame.pack(fill=tk.X, pady=5)

        ttk.Button(action_frame, text="手动生成预览", command=self.run_preview).pack(fill=tk.X)
        ttk.Button(action_frame, text="转换并保存脚本...", command=self.run_conversion).pack(fill=tk.X, pady=5)

        # 状态
        self.status_var = tk.StringVar(value="准备就绪")
        ttk.Label(control_panel, textvariable=self.status_var, relief=tk.SUNKEN).pack(side=tk.BOTTOM, fill=tk.X)

    def select_input(self):
        path = filedialog.askopenfilename(
            title="选择一张图片",
            filetypes=[("图片文件", "*.jpg *.jpeg *.png *.webp")]
        )
        if path:
            self.input_path = path
            self.input_label.config(text=os.path.basename(path))
            self.status_var.set("图片已选择，正在生成初始预览...")
            self.run_preview()

    def run_preview(self, event=None): # event is passed by the slider binding
        if not self.input_path:
            messagebox.showerror("错误", "请先选择一张输入图片。")
            return
        
        current_params = self.get_params()
        if current_params == self.last_params and self.preview_image:
            self.status_var.set("参数未改变，无需更新。")
            return

        self.last_params = current_params
        self.status_var.set("正在处理预览...")
        self.root.update_idletasks()

        thread = threading.Thread(target=self.generate_preview_thread)
        thread.start()

    def get_params(self):
        return {
            "target_width": self.width_var.get(),
            "n_colors": self.colors_var.get(),
            "smoothing": self.smoothing_var.get(),
            "edge_fidelity": self.edge_fidelity_var.get(),
            "stroke_sensitivity": self.stroke_sensitivity_var.get()
        }

    def generate_preview_thread(self):
        try:
            params = self.get_params()
            self.engine.load_image(self.input_path, params["target_width"])
            self.engine.create_edge_map(params["stroke_sensitivity"])
            stylized_image, _ = self.engine.stylize(params["n_colors"], params["smoothing"], params["edge_fidelity"])
            self.preview_image = Image.fromarray(stylized_image)
            self.root.after(0, self.update_preview_image)
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("处理错误", str(e)))
            self.root.after(0, lambda: self.status_var.set("预览生成失败。"))

    def update_preview_image(self):
        label_w, label_h = self.preview_label.winfo_width(), self.preview_label.winfo_height()
        if label_w <= 1 or label_h <= 1: # Wait for window to be drawn
            self.root.after(50, self.update_preview_image)
            return

        img_w, img_h = self.preview_image.size
        ratio = min(label_w / img_w, label_h / img_h)
        new_size = (int(img_w * ratio), int(img_h * ratio))
        display_image = self.preview_image.resize(new_size, Image.Resampling.LANCZOS)

        self.tk_preview_image = ImageTk.PhotoImage(display_image)
        self.preview_label.config(image=self.tk_preview_image, text="")
        self.status_var.set("预览已更新。请继续调整或保存。")

    def run_conversion(self):
        if self.preview_image is None:
            messagebox.showerror("错误", "请先生成一次预览。")
            return

        output_path = filedialog.asksaveasfilename(
            title="将 Turtle 脚本另存为...",
            filetypes=[("Python 文件", "*.py")],
            defaultextension=".py"
        )
        if not output_path:
            return

        self.status_var.set("正在生成最终脚本...")
        self.root.update_idletasks()
        
        thread = threading.Thread(target=self.generate_script_thread, args=(output_path,))
        thread.start()

    def generate_script_thread(self, output_path):
        try:
            params = self.get_params()
            self.engine.load_image(self.input_path, params["target_width"])
            self.engine.create_edge_map(params["stroke_sensitivity"])
            stylized_image, final_colors = self.engine.stylize(
                params["n_colors"], params["smoothing"], params["edge_fidelity"]
            )
            
            contours = self.engine.extract_contours(stylized_image, final_colors)
            h, w = self.engine.original_image.shape[:2]
            turtle_code = self.engine.generate_turtle_code(contours, w, h)

            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(turtle_code)
            
            self.root.after(0, lambda: self.status_var.set(f"成功保存到 {os.path.basename(output_path)}"))
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("转换错误", str(e)))
            self.root.after(0, lambda: self.status_var.set("最终转换失败。"))

# Helper class for Tooltips
class ToolTip:
    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.tooltip = None
        self.widget.bind("<Enter>", self.enter)
        self.widget.bind("<Leave>", self.leave)

    def enter(self, event=None):
        x, y, _, _ = self.widget.bbox("insert")
        x += self.widget.winfo_rootx() + 25
        y += self.widget.winfo_rooty() + 25

        self.tooltip = tk.Toplevel(self.widget)
        self.tooltip.wm_overrideredirect(True)
        self.tooltip.wm_geometry(f"+{x}+{y}")
        
        label = tk.Label(self.tooltip, text=self.text, justify='left',
                         background='#ffffe0', relief='solid', borderwidth=1,
                         font=("tahoma", "8", "normal"))
        label.pack(ipadx=1)

    def leave(self, event=None):
        if self.tooltip:
            self.tooltip.destroy()
            self.tooltip = None

if __name__ == "__main__":
    root = tk.Tk()
    app = VisualConverterApp(root)
    root.mainloop()
