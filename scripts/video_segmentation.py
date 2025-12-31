#!/usr/bin/env python3
"""
DINOv3 Video Segmentation Script

This script performs video segmentation tracking using DINOv3.
It can:
1. Extract frames from a video
2. Generate initial mask using various methods (manual, SAM, or simple thresholding)
3. Propagate segmentation through the video using DINOv3 features

Usage:
    python video_segmentation.py --video /path/to/video.mp4 --output_dir ./output

Requirements:
    - torch, torchvision
    - PIL, numpy, matplotlib
    - opencv-python (cv2)
    - mediapy (optional, for visualization)
"""

import argparse
import os
import sys
from pathlib import Path
import datetime
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as TVT
import torchvision.transforms.functional as TVTF
from PIL import Image
from torch import Tensor, nn
from tqdm import tqdm
import matplotlib.pyplot as plt

# Add dinov3 to path
SCRIPT_DIR = Path(__file__).parent.absolute()
DINOV3_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(DINOV3_ROOT))


class ResizeToMultiple(nn.Module):
    """Resize image so both dimensions are multiples of a given value."""
    def __init__(self, short_side: int, multiple: int):
        super().__init__()
        self.short_side = short_side
        self.multiple = multiple

    def _round_up(self, side: float) -> int:
        import math
        return math.ceil(side / self.multiple) * self.multiple

    def forward(self, img):
        old_width, old_height = TVTF.get_image_size(img)
        if old_width > old_height:
            new_height = self._round_up(self.short_side)
            new_width = self._round_up(old_width * new_height / old_height)
        else:
            new_width = self._round_up(self.short_side)
            new_height = self._round_up(old_height * new_width / old_width)
        return TVTF.resize(img, [new_height, new_width], interpolation=TVT.InterpolationMode.BICUBIC)


def extract_frames(video_path: str, output_dir: str, fps: int = 24, max_frames: int = None) -> list[Image.Image]:
    """Extract frames from video file."""
    print(f"Extracting frames from {video_path}...")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = max(1, int(video_fps / fps))

    print(f"Video FPS: {video_fps}, Total frames: {total_frames}")
    print(f"Extracting every {frame_interval} frame(s) (target: {fps} FPS)")

    frames = []
    frame_idx = 0
    saved_count = 0

    os.makedirs(output_dir, exist_ok=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_frame = Image.fromarray(frame_rgb)
            frames.append(pil_frame)

            # Save frame
            frame_path = os.path.join(output_dir, f"{saved_count:06d}.jpg")
            pil_frame.save(frame_path, quality=95)
            saved_count += 1

            if max_frames and saved_count >= max_frames:
                break

        frame_idx += 1

    cap.release()
    print(f"Extracted {len(frames)} frames")
    return frames


def create_simple_mask(first_frame: Image.Image, method: str = "center") -> np.ndarray:
    """
    Create a simple initial mask for the first frame.

    Methods:
    - "center": Assume center region is the object of interest
    - "foreground": Simple foreground detection using color clustering
    - "sam": Use Segment Anything Model for full scene segmentation
    """
    width, height = first_frame.size
    mask = np.zeros((height, width), dtype=np.uint8)

    if method == "center":
        # Create elliptical mask in center (covers ~40% of image)
        center_x, center_y = width // 2, height // 2
        radius_x, radius_y = width // 3, height // 3

        y, x = np.ogrid[:height, :width]
        ellipse_mask = ((x - center_x) / radius_x) ** 2 + ((y - center_y) / radius_y) ** 2 <= 1
        mask[ellipse_mask] = 1

    elif method == "foreground":
        # Simple foreground detection using GrabCut
        frame_np = np.array(first_frame)

        # Initialize mask for GrabCut
        gc_mask = np.zeros((height, width), dtype=np.uint8)

        # Define a rectangle covering center 60% of image
        rect = (
            int(width * 0.2), int(height * 0.2),
            int(width * 0.6), int(height * 0.6)
        )

        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)

        try:
            cv2.grabCut(frame_np, gc_mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
            # Convert GrabCut mask to binary
            mask = np.where((gc_mask == 2) | (gc_mask == 0), 0, 1).astype(np.uint8)
        except:
            # Fallback to center method
            center_x, center_y = width // 2, height // 2
            radius_x, radius_y = width // 3, height // 3
            y, x = np.ogrid[:height, :width]
            ellipse_mask = ((x - center_x) / radius_x) ** 2 + ((y - center_y) / radius_y) ** 2 <= 1
            mask[ellipse_mask] = 1

    elif method == "sam":
        # Use Segment Anything Model for full scene segmentation
        mask = create_sam_mask(first_frame)

    return mask


def create_sam_mask(first_frame: Image.Image, min_area: int = 1000) -> np.ndarray:
    """
    Use SAM (Segment Anything Model) to create full scene segmentation mask.
    Each detected object gets a unique label.
    """
    try:
        from transformers import SamModel, SamProcessor
        import torch
    except ImportError:
        print("Error: transformers not installed. Install with: pip install transformers")
        print("Falling back to foreground method...")
        return create_simple_mask(first_frame, method="foreground")

    print("Loading SAM model for automatic segmentation...")

    # Use SAM base model
    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        processor = SamProcessor.from_pretrained("facebook/sam-vit-base")
        model = SamModel.from_pretrained("facebook/sam-vit-base")
        model.to(device)
        model.eval()
    except Exception as e:
        print(f"Error loading SAM: {e}")
        print("Falling back to foreground method...")
        return create_simple_mask(first_frame, method="foreground")

    width, height = first_frame.size
    frame_np = np.array(first_frame)

    # Generate grid of input points for automatic mask generation
    print("Generating automatic masks...")

    # Create a grid of points to prompt SAM
    grid_size = 32  # Points per dimension
    points_per_side = grid_size

    x_coords = np.linspace(0, width - 1, points_per_side)
    y_coords = np.linspace(0, height - 1, points_per_side)

    all_masks = []
    all_scores = []

    # Process points in batches
    batch_size = 64
    all_points = []
    for y in y_coords[::4]:  # Sample every 4th point for speed
        for x in x_coords[::4]:
            all_points.append([[[int(x), int(y)]]])

    print(f"Processing {len(all_points)} prompt points...")

    with torch.no_grad():
        for i in range(0, len(all_points), batch_size):
            batch_points = all_points[i:i+batch_size]

            for points in batch_points:
                inputs = processor(
                    first_frame,
                    input_points=points,
                    return_tensors="pt"
                ).to(device)

                outputs = model(**inputs)
                masks = processor.image_processor.post_process_masks(
                    outputs.pred_masks.cpu(),
                    inputs["original_sizes"].cpu(),
                    inputs["reshaped_input_sizes"].cpu()
                )[0]
                scores = outputs.iou_scores.cpu().squeeze()

                # Get best mask for this point
                if scores.dim() == 0:
                    best_idx = 0
                    best_score = scores.item()
                else:
                    best_idx = scores.argmax().item()
                    best_score = scores[best_idx].item()

                best_mask = masks[0, best_idx].numpy()

                if best_score > 0.7:  # Only keep high-confidence masks
                    all_masks.append(best_mask)
                    all_scores.append(best_score)

    print(f"Found {len(all_masks)} candidate masks")

    # Merge overlapping masks and assign unique labels
    if len(all_masks) == 0:
        print("No masks found, falling back to foreground method")
        return create_simple_mask(first_frame, method="foreground")

    # Sort masks by area (larger first)
    mask_areas = [m.sum() for m in all_masks]
    sorted_indices = np.argsort(mask_areas)[::-1]

    # Create final segmentation mask
    final_mask = np.zeros((height, width), dtype=np.uint8)
    label = 1
    used_pixels = np.zeros((height, width), dtype=bool)

    for idx in sorted_indices:
        mask = all_masks[idx]
        area = mask_areas[idx]

        # Skip very small masks
        if area < min_area:
            continue

        # Check overlap with existing masks
        overlap = np.logical_and(mask, used_pixels)
        overlap_ratio = overlap.sum() / max(area, 1)

        # If this mask is mostly new (less than 50% overlap)
        if overlap_ratio < 0.5:
            # Assign new label to non-overlapping parts
            new_pixels = np.logical_and(mask, ~used_pixels)
            if new_pixels.sum() > min_area:
                final_mask[new_pixels] = label
                used_pixels = np.logical_or(used_pixels, mask)
                label += 1

                if label > 20:  # Limit number of segments
                    break

    print(f"Created mask with {label - 1} segments")

    # Clean up
    del model, processor
    if device == "cuda":
        torch.cuda.empty_cache()

    return final_mask


def mask_to_rgb(mask: np.ndarray, num_masks: int) -> np.ndarray:
    """Convert mask indices to RGB visualization."""
    if isinstance(mask, Tensor):
        mask = mask.cpu().numpy()

    background = mask == 0
    mask_vis = mask - 1
    num_masks_vis = num_masks - 1

    if num_masks_vis <= 10:
        mask_rgb = plt.get_cmap("tab10")(mask_vis)[..., :3]
    elif num_masks_vis <= 20:
        mask_rgb = plt.get_cmap("tab20")(mask_vis)[..., :3]
    else:
        mask_rgb = plt.get_cmap("gist_rainbow")(mask_vis / max(1, num_masks_vis - 1))[..., :3]

    mask_rgb = (mask_rgb * 255).astype(np.uint8)
    mask_rgb[background, :] = 0
    return mask_rgb


@torch.no_grad()
def forward(model: nn.Module, img: Tensor) -> Tensor:
    """Extract L2-normalized features from model."""
    feats = model.get_intermediate_layers(img.unsqueeze(0), n=1, reshape=True)[0]
    feats = feats.movedim(-3, -1)
    feats = F.normalize(feats, dim=-1, p=2)
    return feats.squeeze(0)


def make_neighborhood_mask(h: int, w: int, size: float, shape: str = "circle", device: str = "cuda") -> Tensor:
    """Create neighborhood mask for local patch matching."""
    ij = torch.stack(
        torch.meshgrid(
            torch.arange(h, dtype=torch.float32, device=device),
            torch.arange(w, dtype=torch.float32, device=device),
            indexing="ij",
        ),
        dim=-1,
    )
    if shape == "circle":
        ord = 2
    elif shape == "square":
        ord = torch.inf
    else:
        raise ValueError(f"Invalid {shape=}")

    norm = torch.linalg.vector_norm(
        ij[:, :, None, None, :] - ij[None, None, :, :, :],
        ord=ord,
        dim=-1,
    )
    mask = norm <= size
    return mask


def propagate(
    current_features: Tensor,
    context_features: Tensor,
    context_probs: Tensor,
    neighborhood_mask: Tensor,
    topk: int,
    temperature: float,
) -> Tensor:
    """Propagate segmentation labels from context frames to current frame."""
    t, h, w, M = context_probs.shape

    # Compute similarity current -> context
    dot = torch.einsum(
        "ijd, tuvd -> ijtuv",
        current_features,
        context_features,
    )

    # Restrict focus to local neighborhood
    dot = torch.where(
        neighborhood_mask[:, :, None, :, :],
        dot,
        -torch.inf,
    )

    # Select top-k patches inside the neighborhood
    dot = dot.flatten(2, -1).flatten(0, 1)
    k_th_largest = torch.topk(dot, dim=1, k=topk).values
    dot = torch.where(
        dot >= k_th_largest[:, -1:],
        dot,
        -torch.inf,
    )

    # Propagate probabilities from context to current frame
    weights = F.softmax(dot / temperature, dim=1)
    current_probs = torch.mm(
        weights,
        context_probs.flatten(0, 2),
    )

    current_probs = current_probs / current_probs.sum(dim=1, keepdim=True)
    return current_probs.unflatten(0, (h, w))


def postprocess_probs(probs: Tensor) -> Tensor:
    """Normalize probabilities per mask."""
    vmin = probs.flatten(2, 3).min(dim=2).values
    vmax = probs.flatten(2, 3).max(dim=2).values
    probs = (probs - vmin[:, :, None, None]) / (vmax[:, :, None, None] - vmin[:, :, None, None])
    probs = torch.nan_to_num(probs, nan=0)
    return probs


def run_video_segmentation(
    frames: list[Image.Image],
    first_mask_np: np.ndarray,
    model: nn.Module,
    patch_size: int,
    short_side: int = 480,
    max_context_length: int = 7,
    neighborhood_size: int = 12,
    neighborhood_shape: str = "circle",
    topk: int = 5,
    temperature: float = 0.2,
    device: str = "cuda",
) -> tuple[Tensor, Tensor]:
    """
    Run video segmentation tracking using DINOv3.

    Returns:
        mask_predictions: [T, H', W'] tensor of predicted mask indices
        mask_probabilities: [T, M, H', W'] tensor of mask probabilities
    """
    num_frames = len(frames)
    mask_height, mask_width = first_mask_np.shape
    num_masks = int(first_mask_np.max() + 1)

    print(f"Number of frames: {num_frames}")
    print(f"Mask size: {mask_height}x{mask_width}")
    print(f"Number of masks: {num_masks}")

    # Setup transform
    transform = TVT.Compose([
        ResizeToMultiple(short_side=short_side, multiple=patch_size),
        TVT.ToTensor(),
        TVT.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Process first frame
    first_frame = transform(frames[0]).to(device)
    _, frame_height, frame_width = first_frame.shape
    feats_height = frame_height // patch_size
    feats_width = frame_width // patch_size

    print(f"Feature map size: {feats_height}x{feats_width}")

    # Prepare first frame mask
    first_mask = torch.from_numpy(first_mask_np).to(device, dtype=torch.long)
    first_mask = F.interpolate(
        first_mask[None, None, :, :].float(),
        (feats_height, feats_width),
        mode="nearest-exact",
    )[0, 0].long()
    first_probs = F.one_hot(first_mask, num_masks).float()

    # Extract first frame features
    first_feats = forward(model, first_frame)

    # Create neighborhood mask
    neighborhood_mask = make_neighborhood_mask(
        feats_height, feats_width,
        size=neighborhood_size,
        shape=neighborhood_shape,
        device=device,
    )

    # Initialize outputs
    mask_predictions = torch.zeros([num_frames, mask_height, mask_width], dtype=torch.uint8)
    mask_predictions[0] = torch.from_numpy(first_mask_np)

    mask_probabilities = torch.zeros([num_frames, num_masks, mask_height, mask_width])
    mask_probabilities[0] = F.one_hot(
        torch.from_numpy(first_mask_np).long(), num_masks
    ).movedim(-1, -3).float()

    # Queues for context
    features_queue = []
    probs_queue = []

    # Process all frames
    start = time.perf_counter()
    for frame_idx in tqdm(range(1, num_frames), desc="Processing frames"):
        # Extract features
        current_frame = transform(frames[frame_idx]).to(device)
        current_feats = forward(model, current_frame)

        # Prepare context
        context_feats = torch.stack([first_feats, *features_queue], dim=0)
        context_probs = torch.stack([first_probs, *probs_queue], dim=0)

        # Propagate
        current_probs = propagate(
            current_feats,
            context_feats,
            context_probs,
            neighborhood_mask,
            topk,
            temperature,
        )

        # Update queues
        features_queue.append(current_feats)
        probs_queue.append(current_probs)
        if len(features_queue) > max_context_length:
            features_queue.pop(0)
        if len(probs_queue) > max_context_length:
            probs_queue.pop(0)

        # Postprocess
        current_probs_up = F.interpolate(
            current_probs.movedim(-1, -3)[None],
            size=(mask_height, mask_width),
            mode="nearest",
        )
        current_probs_up = postprocess_probs(current_probs_up).squeeze(0)

        mask_probabilities[frame_idx] = current_probs_up
        pred = torch.argmax(current_probs_up, dim=0).to(dtype=torch.uint8)
        mask_predictions[frame_idx] = pred

    if device == "cuda":
        torch.cuda.synchronize()
    end = time.perf_counter()
    print(f"Processing time: {datetime.timedelta(seconds=round(end - start))}")

    return mask_predictions, mask_probabilities


def save_results(
    frames: list[Image.Image],
    mask_predictions: Tensor,
    output_dir: str,
    fps: int = 24,
):
    """Save segmentation results as video and images."""
    os.makedirs(output_dir, exist_ok=True)

    num_masks = int(mask_predictions.max().item() + 1)
    num_frames = len(frames)

    # Save overlay video
    print("Saving output video...")
    first_frame = np.array(frames[0])
    height, width = first_frame.shape[:2]

    video_path = os.path.join(output_dir, "segmentation_result.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(video_path, fourcc, fps, (width * 2, height))

    for i in tqdm(range(num_frames), desc="Saving video"):
        frame_np = np.array(frames[i])
        mask_rgb = mask_to_rgb(mask_predictions[i].numpy(), num_masks)

        # Resize mask to match frame
        mask_rgb_resized = cv2.resize(mask_rgb, (width, height), interpolation=cv2.INTER_NEAREST)

        # Create side-by-side view
        combined = np.hstack([frame_np, mask_rgb_resized])
        combined_bgr = cv2.cvtColor(combined, cv2.COLOR_RGB2BGR)
        video_writer.write(combined_bgr)

    video_writer.release()
    print(f"Video saved to: {video_path}")

    # Save sample frames
    sample_indices = np.linspace(0, num_frames - 1, min(8, num_frames), dtype=int)
    samples_dir = os.path.join(output_dir, "samples")
    os.makedirs(samples_dir, exist_ok=True)

    for idx in sample_indices:
        frame_np = np.array(frames[idx])
        mask_rgb = mask_to_rgb(mask_predictions[idx].numpy(), num_masks)
        mask_rgb_resized = cv2.resize(mask_rgb, (width, height), interpolation=cv2.INTER_NEAREST)

        # Save original frame
        Image.fromarray(frame_np).save(os.path.join(samples_dir, f"frame_{idx:04d}.jpg"))
        # Save mask
        Image.fromarray(mask_rgb_resized).save(os.path.join(samples_dir, f"mask_{idx:04d}.png"))
        # Save overlay
        overlay = (frame_np.astype(float) * 0.5 + mask_rgb_resized.astype(float) * 0.5).astype(np.uint8)
        Image.fromarray(overlay).save(os.path.join(samples_dir, f"overlay_{idx:04d}.jpg"))

    print(f"Sample frames saved to: {samples_dir}")


def main():
    parser = argparse.ArgumentParser(description="DINOv3 Video Segmentation")
    parser.add_argument("--video", type=str, required=True, help="Path to input video")
    parser.add_argument("--output_dir", type=str, default="./segmentation_output", help="Output directory")
    parser.add_argument("--mask", type=str, default=None, help="Path to first frame mask (PNG). If not provided, auto-generate.")
    parser.add_argument("--mask_method", type=str, default="foreground", choices=["center", "foreground", "sam"],
                        help="Method to generate initial mask if not provided (sam for full scene)")
    parser.add_argument("--model", type=str, default="dinov3_vitl16",
                        choices=["dinov3_vits16", "dinov3_vitb16", "dinov3_vitl16",
                                 "dinov2_vits14", "dinov2_vitb14", "dinov2_vitl14"],
                        help="DINOv3 or DINOv2 model to use")
    parser.add_argument("--weights", type=str, default=None,
                        help="Path to local model weights file (.pth)")
    parser.add_argument("--use_hf", action="store_true",
                        help="Load model from Hugging Face instead of local/fbaipublicfiles")
    parser.add_argument("--fps", type=int, default=24, help="FPS for frame extraction")
    parser.add_argument("--max_frames", type=int, default=None, help="Maximum number of frames to process")
    parser.add_argument("--short_side", type=int, default=480, help="Short side resolution for processing")
    parser.add_argument("--max_context", type=int, default=7, help="Maximum context length")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    frames_dir = os.path.join(args.output_dir, "frames")

    # Extract frames
    frames = extract_frames(args.video, frames_dir, fps=args.fps, max_frames=args.max_frames)

    if len(frames) == 0:
        print("Error: No frames extracted from video")
        return

    # Load or create mask
    if args.mask and os.path.exists(args.mask):
        print(f"Loading mask from {args.mask}")
        first_mask_np = np.array(Image.open(args.mask))
    else:
        print(f"Creating initial mask using '{args.mask_method}' method...")
        first_mask_np = create_simple_mask(frames[0], method=args.mask_method)

        # Save generated mask
        mask_path = os.path.join(args.output_dir, "first_frame_mask.png")
        Image.fromarray(first_mask_np).save(mask_path)
        print(f"Generated mask saved to: {mask_path}")

    # Visualize first frame and mask
    first_frame_np = np.array(frames[0])
    num_masks = int(first_mask_np.max() + 1)
    mask_rgb = mask_to_rgb(first_mask_np, num_masks)

    # Resize mask for visualization if needed
    if mask_rgb.shape[:2] != first_frame_np.shape[:2]:
        mask_rgb = cv2.resize(mask_rgb, (first_frame_np.shape[1], first_frame_np.shape[0]),
                             interpolation=cv2.INTER_NEAREST)

    preview_path = os.path.join(args.output_dir, "mask_preview.jpg")
    overlay = (first_frame_np.astype(float) * 0.5 + mask_rgb.astype(float) * 0.5).astype(np.uint8)
    Image.fromarray(overlay).save(preview_path)
    print(f"Mask preview saved to: {preview_path}")

    # Load model
    print(f"Loading DINOv3 model: {args.model}...")

    if args.weights:
        # Load with local weights file
        print(f"Using local weights: {args.weights}")
        model = torch.hub.load(
            repo_or_dir=str(DINOV3_ROOT),
            model=args.model,
            source="local",
            weights=args.weights,
        )
        model.to(args.device)
        model.eval()
        patch_size = model.patch_size
    elif args.use_hf:
        # Load from Hugging Face
        print("Loading from Hugging Face Transformers...")
        try:
            from transformers import AutoModel, AutoImageProcessor

            hf_model_map = {
                "dinov3_vits16": "facebook/dinov3-vits16-pretrain-lvd1689m",
                "dinov3_vitb16": "facebook/dinov3-vitb16-pretrain-lvd1689m",
                "dinov3_vitl16": "facebook/dinov3-vitl16-pretrain-lvd1689m",
                "dinov2_vits14": "facebook/dinov2-small",
                "dinov2_vitb14": "facebook/dinov2-base",
                "dinov2_vitl14": "facebook/dinov2-large",
            }
            hf_model_name = hf_model_map.get(args.model, "facebook/dinov2-large")
            print(f"Loading HF model: {hf_model_name}")

            # Determine patch size based on model
            if "dinov2" in args.model:
                model_patch_size = 14
            else:
                model_patch_size = 16

            hf_model = AutoModel.from_pretrained(hf_model_name, trust_remote_code=True)
            hf_model.to(args.device)
            hf_model.eval()

            # Wrap HF model to match expected interface
            class HFModelWrapper(nn.Module):
                def __init__(self, hf_model, patch_size=16):
                    super().__init__()
                    self.model = hf_model
                    self.patch_size = patch_size
                    self.embed_dim = hf_model.config.hidden_size

                def get_intermediate_layers(self, x, n=1, reshape=True):
                    outputs = self.model(x, output_hidden_states=True)
                    # Get last n hidden states (excluding CLS token)
                    hidden_states = outputs.hidden_states[-n:]
                    results = []
                    for hs in hidden_states:
                        # Remove CLS token and reshape
                        patch_tokens = hs[:, 1:, :]  # [B, N, D]
                        if reshape:
                            B, N, D = patch_tokens.shape
                            h = w = int(N ** 0.5)
                            patch_tokens = patch_tokens.reshape(B, h, w, D).permute(0, 3, 1, 2)  # [B, D, h, w]
                        results.append(patch_tokens)
                    return results

            model = HFModelWrapper(hf_model, patch_size=model_patch_size)
            patch_size = model.patch_size
        except ImportError:
            print("Error: transformers library not installed. Install with: pip install transformers")
            return
    elif args.model.startswith("dinov2"):
        # Load DINOv2 from torch.hub (publicly available)
        print(f"Loading DINOv2 model from torch.hub...")
        dinov2_hub_map = {
            "dinov2_vits14": "dinov2_vits14",
            "dinov2_vitb14": "dinov2_vitb14",
            "dinov2_vitl14": "dinov2_vitl14",
        }
        hub_model_name = dinov2_hub_map.get(args.model, "dinov2_vitl14")
        model = torch.hub.load("facebookresearch/dinov2", hub_model_name)
        model.to(args.device)
        model.eval()
        patch_size = 14  # DINOv2 uses patch size 14
    else:
        # Try default torch.hub load
        model = torch.hub.load(
            repo_or_dir=str(DINOV3_ROOT),
            model=args.model,
            source="local",
        )
        model.to(args.device)
        model.eval()
        patch_size = model.patch_size

    print(f"Model loaded. Patch size: {patch_size}")
    print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")

    # Run segmentation
    with torch.no_grad():
        mask_predictions, mask_probabilities = run_video_segmentation(
            frames=frames,
            first_mask_np=first_mask_np,
            model=model,
            patch_size=patch_size,
            short_side=args.short_side,
            max_context_length=args.max_context,
            device=args.device,
        )

    print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")

    # Save results
    save_results(frames, mask_predictions, args.output_dir, fps=args.fps)

    print("\nDone!")
    print(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
