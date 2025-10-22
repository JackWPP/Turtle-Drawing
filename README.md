# 图像到 Turtle 绘图转换器

这个项目能够将栅格图像（JPG, PNG）转换为使用 Python turtle 库的可执行绘图脚本。

## 功能特点

- 🎨 支持多种图像格式（JPG, PNG）
- 🔢 可配置颜色数量（2-256种颜色）
- ⚡ 性能优化的瞬间渲染
- 📐 自动轮廓提取和路径简化
- 🖼️ 坐标系自动转换

## 安装和使用

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 基本使用

```bash
python converter.py --input 图像文件.jpg --output 输出脚本.py --colors 16
```

### 3. 参数说明

- `--input, -i`: 输入图像路径（必需）
- `--output, -o`: 输出Python脚本路径（必需）
- `--colors, -c`: 颜色数量（默认：16）
- `--width, -w`: 处理时的目标宽度（默认：500）

### 4. 使用示例

```bash
# 转换卡通图像，使用16种颜色
python converter.py -i cartoon.png -o drawing.py -c 16

# 转换Logo，使用8种颜色，目标宽度800像素
python converter.py -i logo.jpg -o logo_drawing.py -c 8 -w 800
```

## 项目结构

```
Turtle Drawing/
├── converter.py          # 主转换器程序
├── requirements.txt      # 依赖列表
├── create_test_image.py  # 测试图像生成器
├── CLAUDE.md            # Claude Code 开发指南
├── README.md            # 项目说明文档
├── mission.md           # 项目需求文档
├── src/                 # 源代码目录
├── output/              # 生成的脚本目录
├── examples/            # 示例图像目录
└── .claude/             # Claude Code 配置
```

## 测试

1. 创建测试图像：
```bash
python create_test_image.py
```

2. 转换测试图像：
```bash
python converter.py -i examples/test_image.png -o output/test_drawing.py -c 8
```

3. 运行生成的绘图脚本：
```bash
python output/test_drawing.py
```

## 适用场景

✅ **适合的图像类型**：
- 卡通和动漫风格图像
- Logo和图标
- 轮廓清晰的图形
- 颜色分明的插画

❌ **不适合的图像类型**：
- 照片和写实图像
- 复杂的渐变色彩
- 细节过于复杂的图像

## 技术原理

1. **图像预处理**：调整尺寸，保持宽高比
2. **颜色量化**：使用K-Means聚类减少颜色数量
3. **轮廓提取**：为每种颜色创建掩码，提取边界轮廓
4. **路径简化**：使用Douglas-Peucker算法平滑路径
5. **坐标转换**：从OpenCV坐标系（左上角原点）转换到Turtle坐标系（中心原点）
6. **代码生成**：生成优化的Turtle绘图指令，包含性能优化

## 性能优化

生成的Turtle脚本包含以下优化：
- `screen.tracer(0, 0)` - 禁用动画，实现瞬间渲染
- `t.speed(0)` - 设置最快绘制速度
- `screen.update()` - 一次性刷新屏幕

## 故障排除

### 常见问题

1. **依赖安装失败**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

2. **图像无法读取**
   - 检查图像路径是否正确
   - 确保图像格式受支持（JPG, PNG）

3. **生成的脚本运行出错**
   - 检查Python版本（需要3.8+）
   - 确保turtle库可用（Python标准库）

### 调试技巧

- 使用较少的颜色数量（如8种）进行测试
- 使用较小的目标宽度（如300-500像素）提高处理速度
- 检查生成的脚本内容，确保坐标和颜色值正确

## 开发说明

详细的开发指南请参考 [CLAUDE.md](CLAUDE.md)。

## 许可证

本项目由 Claude Code 生成，仅用于学习和研究目的。