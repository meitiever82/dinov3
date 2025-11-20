# DINOv3 线特征提取模块 / Line Feature Extraction Module

[English](#english) | [中文](#中文)

---

## 中文

### 概述

这个模块基于 DINOv3 的语义分割能力，实现了**只提取已知物体上的线段**的功能。它结合了：

1. **DINOv3 语义分割**：识别图像中的不同物体类别
2. **LSD 线段检测**：使用 OpenCV 的 Line Segment Detector 检测线段
3. **智能过滤**：只保留位于目标物体区域内的线段

### 核心特性

- ✅ 基于语义分割的物体识别
- ✅ 高精度的线段检测（LSD 算法）
- ✅ 可配置的过滤参数
- ✅ 支持多类别独立提取
- ✅ 完整的可视化工具
- ✅ 灵活的配置选项

### 安装依赖

```bash
pip install opencv-python matplotlib torch torchvision pillow numpy
```

### 快速开始

#### 1. 基本使用

```python
import torch
from PIL import Image
from dinov3.eval.line_extraction import ObjectLineExtractor, LineExtractionConfig

# 加载 DINOv3 分割模型
segmentor = torch.hub.load('facebookresearch/dinov3', 'dinov3_vits16_ade20k_linear')

# 创建线特征提取器
extractor = ObjectLineExtractor(segmentor_model=segmentor)

# 加载图像
image = Image.open('example.jpg')

# 提取指定类别（如人物和汽车）的线段
# ADE20K: 13=person, 21=car
lines = extractor.extract_lines(image, target_classes=[13, 21])

print(f"提取到 {len(lines)} 条线段")
```

#### 2. 获取详细结果

```python
# 返回所有中间结果
results = extractor.extract_lines(
    image,
    target_classes=[13, 21],
    return_intermediate=True
)

# 结果包含:
# - lines: 过滤后的线段
# - all_lines: 检测到的所有线段
# - seg_map: 语义分割图
# - confidence: 置信度图
# - mask: 目标物体的二值掩码
# - coverage_ratios: 每条线段的覆盖率
```

#### 3. 按类别分别提取

```python
# 为每个类别单独提取线段
lines_per_class = extractor.extract_lines_per_class(
    image,
    target_classes=[1, 2, 5, 13]  # wall, building, tree, person
)

# 遍历每个类别
for class_id, lines in lines_per_class.items():
    print(f"类别 {class_id}: {len(lines)} 条线段")
```

### 配置参数

```python
from dinov3.eval.line_extraction import LineExtractionConfig

config = LineExtractionConfig(
    # LSD 线段检测参数
    lsd_scale=0.8,              # LSD 缩放因子
    lsd_sigma_scale=0.6,        # 高斯滤波 sigma
    lsd_quant=2.0,              # 梯度量化阈值
    lsd_ang_th=22.5,            # 梯度角度容差（度）
    lsd_log_eps=0.0,            # 检测阈值
    lsd_density_th=0.7,         # 最小区域密度
    lsd_n_bins=1024,            # 伪排序的 bin 数量

    # 线段过滤参数
    min_line_length=10.0,       # 最小线段长度（像素）
    line_sample_points=10,      # 线段采样点数
    mask_threshold=0.5,         # 最小掩码覆盖率（0-1）

    # 分割参数
    seg_resize=None,            # 分割时图像大小 (H, W) 或 None
    seg_confidence_threshold=0.5,  # 分割置信度阈值
)

extractor = ObjectLineExtractor(segmentor, config=config)
```

### 可视化工具

#### 1. 综合对比图

```python
from dinov3.eval.line_extraction.visualization import create_comparison_figure

results = extractor.extract_lines(image, target_classes=[13], return_intermediate=True)

fig = create_comparison_figure(
    image,
    results,
    class_names={13: 'person', 21: 'car'},
    save_path='output/comparison.png'
)
```

显示内容：
- 原始图像
- 语义分割结果
- 置信度热图
- 目标物体掩码
- 所有检测的线段
- 过滤后的线段

#### 2. 分类别可视化

```python
from dinov3.eval.line_extraction.visualization import create_per_class_figure

lines_per_class = extractor.extract_lines_per_class(image, target_classes=[1, 2, 13])

fig = create_per_class_figure(
    image,
    lines_per_class,
    class_names={1: 'wall', 2: 'building', 13: 'person'},
    save_path='output/per_class.png'
)
```

#### 3. 简单绘制线段

```python
from dinov3.eval.line_extraction.visualization import draw_lines
import numpy as np

# 在图像上绘制线段
img_with_lines = draw_lines(
    image,
    lines,
    color=(0, 255, 0),  # 绿色
    thickness=2
)
```

### 命令行使用

提供了完整的命令行示例脚本：

```bash
# 基本使用
python examples/line_extraction_example.py --image path/to/image.jpg

# 指定目标类别（人物）
python examples/line_extraction_example.py \
    --image path/to/image.jpg \
    --classes 13

# 调整过滤参数
python examples/line_extraction_example.py \
    --image path/to/image.jpg \
    --classes 1 2 5 \
    --min-line-length 20.0 \
    --mask-threshold 0.7

# 按类别分别提取
python examples/line_extraction_example.py \
    --image path/to/image.jpg \
    --per-class \
    --output-dir output/per_class

# 使用更大的模型
python examples/line_extraction_example.py \
    --image path/to/image.jpg \
    --model dinov3_vitl16_ade20k_linear
```

### ADE20K 常用类别

| 类别ID | 名称 | 说明 |
|--------|------|------|
| 1 | wall | 墙壁 |
| 2 | building | 建筑 |
| 5 | tree | 树木 |
| 7 | road | 道路 |
| 9 | windowpane | 窗户 |
| 13 | person | 人物 |
| 15 | door | 门 |
| 16 | table | 桌子 |
| 20 | chair | 椅子 |
| 21 | car | 汽车 |

完整的 ADE20K 类别列表包含 150 个类别。

### 工作流程

```
输入图像
   ↓
DINOv3 语义分割
   ↓
创建目标物体掩码
   ↓
LSD 线段检测
   ↓
线段-掩码相交检测
   ↓
过滤并输出线段
```

### 参数调优建议

#### 提高精度（减少误检）

```python
config = LineExtractionConfig(
    min_line_length=20.0,        # 增加最小长度
    mask_threshold=0.8,          # 提高掩码覆盖率要求
    line_sample_points=20,       # 增加采样点
    seg_confidence_threshold=0.7, # 提高分割置信度
)
```

#### 提高召回率（捕获更多线段）

```python
config = LineExtractionConfig(
    min_line_length=5.0,         # 降低最小长度
    mask_threshold=0.3,          # 降低掩码覆盖率要求
    lsd_log_eps=-0.5,           # 降低检测阈值
    seg_confidence_threshold=0.3, # 降低分割置信度
)
```

### API 参考

#### ObjectLineExtractor

**方法：**

- `extract_lines(image, target_classes, return_intermediate)`: 提取线段
- `extract_lines_per_class(image, target_classes)`: 按类别提取线段
- `segment_image(image)`: 执行语义分割
- `detect_lines(image)`: 检测所有线段
- `filter_lines_by_mask(lines, mask)`: 根据掩码过滤线段

#### 可视化函数

- `draw_lines(image, lines, color, thickness)`: 绘制线段
- `draw_lines_per_class(image, lines_per_class, class_colors)`: 分类别绘制
- `create_comparison_figure(image, results, ...)`: 创建对比图
- `create_per_class_figure(image, lines_per_class, ...)`: 创建分类别图
- `save_lines_to_file(lines, filepath, format)`: 保存线段到文件

---

## English

### Overview

This module implements **line feature extraction from known objects only** based on DINOv3's semantic segmentation capabilities. It combines:

1. **DINOv3 Semantic Segmentation**: Identify different object categories in images
2. **LSD Line Detection**: Detect line segments using OpenCV's Line Segment Detector
3. **Smart Filtering**: Keep only line segments within target object regions

### Key Features

- ✅ Object recognition based on semantic segmentation
- ✅ High-precision line detection (LSD algorithm)
- ✅ Configurable filtering parameters
- ✅ Per-class extraction support
- ✅ Complete visualization tools
- ✅ Flexible configuration options

### Installation

```bash
pip install opencv-python matplotlib torch torchvision pillow numpy
```

### Quick Start

#### 1. Basic Usage

```python
import torch
from PIL import Image
from dinov3.eval.line_extraction import ObjectLineExtractor, LineExtractionConfig

# Load DINOv3 segmentation model
segmentor = torch.hub.load('facebookresearch/dinov3', 'dinov3_vits16_ade20k_linear')

# Create line extractor
extractor = ObjectLineExtractor(segmentor_model=segmentor)

# Load image
image = Image.open('example.jpg')

# Extract lines from specific classes (e.g., person and car)
# ADE20K: 13=person, 21=car
lines = extractor.extract_lines(image, target_classes=[13, 21])

print(f"Extracted {len(lines)} line segments")
```

#### 2. Get Detailed Results

```python
# Return all intermediate results
results = extractor.extract_lines(
    image,
    target_classes=[13, 21],
    return_intermediate=True
)

# Results contain:
# - lines: Filtered line segments
# - all_lines: All detected line segments
# - seg_map: Semantic segmentation map
# - confidence: Confidence map
# - mask: Binary mask of target objects
# - coverage_ratios: Coverage ratio for each line
```

#### 3. Per-Class Extraction

```python
# Extract lines separately for each class
lines_per_class = extractor.extract_lines_per_class(
    image,
    target_classes=[1, 2, 5, 13]  # wall, building, tree, person
)

# Iterate through each class
for class_id, lines in lines_per_class.items():
    print(f"Class {class_id}: {len(lines)} lines")
```

### Configuration Parameters

```python
from dinov3.eval.line_extraction import LineExtractionConfig

config = LineExtractionConfig(
    # LSD line detection parameters
    lsd_scale=0.8,              # LSD scale factor
    lsd_sigma_scale=0.6,        # Gaussian filter sigma
    lsd_quant=2.0,              # Gradient quantization threshold
    lsd_ang_th=22.5,            # Gradient angle tolerance (degrees)
    lsd_log_eps=0.0,            # Detection threshold
    lsd_density_th=0.7,         # Minimal region density
    lsd_n_bins=1024,            # Number of bins in pseudo-ordering

    # Line filtering parameters
    min_line_length=10.0,       # Minimum line length (pixels)
    line_sample_points=10,      # Number of sample points on line
    mask_threshold=0.5,         # Minimum mask coverage ratio (0-1)

    # Segmentation parameters
    seg_resize=None,            # Image resize for segmentation (H, W) or None
    seg_confidence_threshold=0.5,  # Segmentation confidence threshold
)

extractor = ObjectLineExtractor(segmentor, config=config)
```

### Visualization Tools

#### 1. Comprehensive Comparison

```python
from dinov3.eval.line_extraction.visualization import create_comparison_figure

results = extractor.extract_lines(image, target_classes=[13], return_intermediate=True)

fig = create_comparison_figure(
    image,
    results,
    class_names={13: 'person', 21: 'car'},
    save_path='output/comparison.png'
)
```

Shows:
- Original image
- Semantic segmentation result
- Confidence heatmap
- Target object mask
- All detected lines
- Filtered lines

#### 2. Per-Class Visualization

```python
from dinov3.eval.line_extraction.visualization import create_per_class_figure

lines_per_class = extractor.extract_lines_per_class(image, target_classes=[1, 2, 13])

fig = create_per_class_figure(
    image,
    lines_per_class,
    class_names={1: 'wall', 2: 'building', 13: 'person'},
    save_path='output/per_class.png'
)
```

#### 3. Simple Line Drawing

```python
from dinov3.eval.line_extraction.visualization import draw_lines
import numpy as np

# Draw lines on image
img_with_lines = draw_lines(
    image,
    lines,
    color=(0, 255, 0),  # Green
    thickness=2
)
```

### Command-Line Usage

Complete example script provided:

```bash
# Basic usage
python examples/line_extraction_example.py --image path/to/image.jpg

# Specify target classes (person)
python examples/line_extraction_example.py \
    --image path/to/image.jpg \
    --classes 13

# Adjust filtering parameters
python examples/line_extraction_example.py \
    --image path/to/image.jpg \
    --classes 1 2 5 \
    --min-line-length 20.0 \
    --mask-threshold 0.7

# Per-class extraction
python examples/line_extraction_example.py \
    --image path/to/image.jpg \
    --per-class \
    --output-dir output/per_class

# Use larger model
python examples/line_extraction_example.py \
    --image path/to/image.jpg \
    --model dinov3_vitl16_ade20k_linear
```

### Common ADE20K Classes

| Class ID | Name | Description |
|----------|------|-------------|
| 1 | wall | Walls |
| 2 | building | Buildings |
| 5 | tree | Trees |
| 7 | road | Roads |
| 9 | windowpane | Windows |
| 13 | person | People |
| 15 | door | Doors |
| 16 | table | Tables |
| 20 | chair | Chairs |
| 21 | car | Cars |

The complete ADE20K dataset contains 150 classes.

### Workflow

```
Input Image
   ↓
DINOv3 Semantic Segmentation
   ↓
Create Target Object Mask
   ↓
LSD Line Detection
   ↓
Line-Mask Intersection Test
   ↓
Filter and Output Lines
```

### Parameter Tuning Tips

#### Improve Precision (Reduce False Positives)

```python
config = LineExtractionConfig(
    min_line_length=20.0,        # Increase minimum length
    mask_threshold=0.8,          # Higher mask coverage requirement
    line_sample_points=20,       # More sample points
    seg_confidence_threshold=0.7, # Higher segmentation confidence
)
```

#### Improve Recall (Capture More Lines)

```python
config = LineExtractionConfig(
    min_line_length=5.0,         # Lower minimum length
    mask_threshold=0.3,          # Lower mask coverage requirement
    lsd_log_eps=-0.5,           # Lower detection threshold
    seg_confidence_threshold=0.3, # Lower segmentation confidence
)
```

### API Reference

#### ObjectLineExtractor

**Methods:**

- `extract_lines(image, target_classes, return_intermediate)`: Extract line segments
- `extract_lines_per_class(image, target_classes)`: Extract lines per class
- `segment_image(image)`: Perform semantic segmentation
- `detect_lines(image)`: Detect all line segments
- `filter_lines_by_mask(lines, mask)`: Filter lines by mask

#### Visualization Functions

- `draw_lines(image, lines, color, thickness)`: Draw line segments
- `draw_lines_per_class(image, lines_per_class, class_colors)`: Draw per-class lines
- `create_comparison_figure(image, results, ...)`: Create comparison figure
- `create_per_class_figure(image, lines_per_class, ...)`: Create per-class figure
- `save_lines_to_file(lines, filepath, format)`: Save lines to file

### Citation

If you use this module in your research, please cite DINOv3:

```bibtex
@misc{oquab2023dinov2,
  title={DINOv2: Learning Robust Visual Features without Supervision},
  author={Oquab, Maxime and Darcet, Timothée and Moutakanni, Theo and Vo, Huy V. and Szafraniec, Marc and Khalidov, Vasil and Fernandez, Pierre and Haziza, Daniel and Massa, Francisco and El-Nouby, Alaaeldin and Howes, Russell and Huang, Po-Yao and Xu, Hu and Sharma, Vasu and Li, Shang-Wen and Galuba, Wojciech and Rabbat, Mike and Assran, Mido and Ballas, Nicolas and Synnaeve, Gabriel and Misra, Ishan and Jegou, Herve and Mairal, Julien and Labatut, Patrick and Joulin, Armand and Bojanowski, Piotr},
  journal={arXiv:2304.07193},
  year={2023}
}
```

### License

This code is licensed under the Apache License, Version 2.0.
