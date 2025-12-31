# DINOv3 视频分割与深度估计 - 工作总结

## 已完成的工作

### 1. 视频分割脚本
创建了 `scripts/video_segmentation.py`，支持：
- **SAM + DINOv3/DINOv2** 组合进行视频分割
- SAM 负责第一帧的全场景分割（自动检测所有区域）
- DINOv3/DINOv2 负责帧间特征匹配和mask传播

### 2. 使用方法

#### 基本命令
```bash
# 激活环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate dinov3

# 运行视频分割 (SAM + DINOv3)
python scripts/video_segmentation.py \
    --video ~/Videos/b1test_261230_5x.mp4 \
    --output_dir ./output_dinov3_1000 \
    --max_frames 1000 \
    --short_side 480 \
    --model dinov3_vits16 \
    --weights /home/steve/Downloads/DINOV3-pth/dinov3_vits16_pretrain_lvd1689m-08c60483.pth \
    --device cpu \
    --mask_method sam
```

#### 关键参数
| 参数 | 说明 |
|------|------|
| `--mask_method sam` | 使用SAM进行全场景分割（推荐） |
| `--mask_method grabcut` | 使用GrabCut进行前景分割 |
| `--model dinov3_vits16` | 使用DINOv3 ViT-S/16模型 |
| `--weights` | 本地权重文件路径 |
| `--short_side` | 视频短边分辨率 |
| `--device cpu` | 使用CPU（无NVIDIA GPU时） |

### 3. 已下载的模型权重

#### DINOv3 权重 (需重新确认路径)
- `dinov3_vits16_pretrain_lvd1689m-08c60483.pth` (83MB) - ViT-S/16
- `dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth` (110MB) - ViT-S/16 plus
- ConvNeXt 变体若干

#### DINOv2 权重 (缓存)
- `~/.cache/torch/hub/checkpoints/dinov2_vitl14_pretrain.pth` (1.2GB) - ViT-L/14
- `~/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth` (85MB) - ViT-S/14

#### SAM 权重 (缓存)
- `~/.cache/huggingface/hub/models--facebook--sam-vit-base/`

### 4. 输出结果
- 分割视频保存在 `output_dinov3_1000/segmentation.mp4`
- 每帧mask保存在 `output_dinov3_1000/masks/`
- 第一帧带mask可视化保存在 `output_dinov3_1000/frame_0_with_masks.png`

---

## 待探索的功能

### 1. 特征点跟踪
**想法**: 在每个SAM分割区域内提取特征点，然后在整个视频中跟踪这些特征点。

可能的实现方式：
- 在每个mask区域内提取DINOv3 patch特征
- 使用特征相似度进行帧间点匹配
- 输出特征点轨迹

### 2. 深度估计
**DINOv3 支持深度恢复！**

架构：
- 使用 DPT (Dense Prediction Transformer) 头
- 深度范围：0.001 - 100 米
- 骨干网络：ViT-L/16 或 ViT-7B/16

API：
```python
import torch
depther = torch.hub.load('facebookresearch/dinov3', 'dinov3_vit7b16_dd')
```

深度模型位置：
- `dinov3/eval/depth/` - 训练和评估代码
- `dinov3/hub/depthers.py` - Hub API

需要下载的权重：
- `dinov3_vit7b16_synthmix_dpt_head-02040be1.pth` (深度头)
- `dinov3_vit7b16_pretrain_lvd1689m.pth` (骨干网络)

**注意**：深度模型需要 ViT-7B（70亿参数），比较大，可能需要GPU

---

## 已修复的问题

1. **CUDA 依赖**: 修复了 `make_neighborhood_mask()` 函数的硬编码 `device="cuda"`
2. **torch.cuda.synchronize()**: 添加了条件判断，支持CPU运行
3. **SAM 索引错误**: 修复了 `scores` tensor 维度处理
4. **部分分割问题**: 从GrabCut切换到SAM实现全场景分割

---

## 环境信息

- Conda环境: `dinov3`
- 设备: CPU（无NVIDIA GPU）
- 处理速度: ~3.5-4 it/s (CPU, ViT-S, 480p)

---

## 下一步计划

1. [ ] 实现特征点提取和跟踪功能
2. [ ] 测试深度估计功能（可能需要更强硬件）
3. [ ] 优化处理速度（考虑更小的模型或降低分辨率）

---

*最后更新: 2025-12-31*
