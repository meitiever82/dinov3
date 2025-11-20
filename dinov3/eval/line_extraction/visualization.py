# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
Visualization utilities for line extraction results.
"""

from typing import Optional, Union, List, Dict
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


def draw_lines(
    image: Union[Image.Image, np.ndarray],
    lines: np.ndarray,
    color: tuple = (0, 255, 0),
    thickness: int = 2,
    copy: bool = True,
) -> np.ndarray:
    """
    Draw line segments on an image.

    Args:
        image: Input image (PIL Image or numpy array)
        lines: Array of line segments, shape (N, 4) with format [x1, y1, x2, y2]
        color: Line color in RGB format
        thickness: Line thickness in pixels
        copy: If True, draw on a copy of the image

    Returns:
        Image with drawn lines (numpy array)
    """
    # Convert to numpy array
    if isinstance(image, Image.Image):
        img_array = np.array(image)
    else:
        img_array = image

    if copy:
        img_array = img_array.copy()

    # Draw lines
    for line in lines:
        x1, y1, x2, y2 = line.astype(int)
        cv2.line(img_array, (x1, y1), (x2, y2), color, thickness)

    return img_array


def draw_lines_per_class(
    image: Union[Image.Image, np.ndarray],
    lines_per_class: Dict[int, np.ndarray],
    class_colors: Optional[Dict[int, tuple]] = None,
    thickness: int = 2,
) -> np.ndarray:
    """
    Draw line segments with different colors for each class.

    Args:
        image: Input image (PIL Image or numpy array)
        lines_per_class: Dictionary mapping class index to line segments
        class_colors: Dictionary mapping class index to RGB colors.
                     If None, uses a default color palette.
        thickness: Line thickness in pixels

    Returns:
        Image with drawn lines (numpy array)
    """
    # Convert to numpy array
    if isinstance(image, Image.Image):
        img_array = np.array(image)
    else:
        img_array = img_array.copy()

    # Default color palette
    if class_colors is None:
        default_colors = [
            (255, 0, 0),    # Red
            (0, 255, 0),    # Green
            (0, 0, 255),    # Blue
            (255, 255, 0),  # Yellow
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Cyan
            (255, 128, 0),  # Orange
            (128, 0, 255),  # Purple
        ]
        class_colors = {
            cls: default_colors[i % len(default_colors)]
            for i, cls in enumerate(sorted(lines_per_class.keys()))
        }

    # Draw lines for each class
    for cls, lines in lines_per_class.items():
        color = class_colors.get(cls, (255, 255, 255))
        img_array = draw_lines(img_array, lines, color, thickness, copy=False)

    return img_array


def visualize_segmentation(
    seg_map: np.ndarray,
    num_classes: Optional[int] = None,
    cmap: str = 'tab20',
) -> np.ndarray:
    """
    Visualize segmentation map with colors.

    Args:
        seg_map: Segmentation map (H, W) with class indices
        num_classes: Number of classes (if None, inferred from seg_map)
        cmap: Matplotlib colormap name

    Returns:
        RGB visualization (H, W, 3)
    """
    if num_classes is None:
        num_classes = seg_map.max() + 1

    # Get colormap
    cm = plt.get_cmap(cmap)
    colors = cm(np.linspace(0, 1, num_classes))[:, :3]

    # Create RGB image
    h, w = seg_map.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)

    for cls in range(num_classes):
        mask = seg_map == cls
        rgb[mask] = (colors[cls] * 255).astype(np.uint8)

    return rgb


def create_comparison_figure(
    image: Union[Image.Image, np.ndarray],
    results: Dict,
    class_names: Optional[Dict[int, str]] = None,
    class_colors: Optional[Dict[int, tuple]] = None,
    figsize: tuple = (20, 10),
    save_path: Optional[str] = None,
):
    """
    Create a comprehensive comparison figure showing all results.

    Args:
        image: Input image (PIL Image or numpy array)
        results: Dictionary from extract_lines with return_intermediate=True
        class_names: Optional dictionary mapping class indices to names
        class_colors: Optional dictionary mapping class indices to RGB colors
        figsize: Figure size (width, height) in inches
        save_path: If provided, save the figure to this path
    """
    # Convert to numpy array
    if isinstance(image, Image.Image):
        img_array = np.array(image)
    else:
        img_array = image

    # Create figure
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    axes = axes.flatten()

    # 1. Original image
    axes[0].imshow(img_array)
    axes[0].set_title('Original Image', fontsize=14, fontweight='bold')
    axes[0].axis('off')

    # 2. Segmentation map
    seg_viz = visualize_segmentation(results['seg_map'])
    axes[1].imshow(seg_viz)
    axes[1].set_title('Semantic Segmentation', fontsize=14, fontweight='bold')
    axes[1].axis('off')

    # 3. Confidence map
    axes[2].imshow(results['confidence'], cmap='viridis')
    axes[2].set_title('Segmentation Confidence', fontsize=14, fontweight='bold')
    axes[2].axis('off')
    plt.colorbar(axes[2].images[0], ax=axes[2], fraction=0.046, pad=0.04)

    # 4. Object mask
    axes[3].imshow(img_array)
    mask_overlay = np.zeros_like(img_array)
    mask_overlay[results['mask'] > 0] = [0, 255, 0]
    axes[3].imshow(mask_overlay, alpha=0.4)
    axes[3].set_title('Target Object Mask', fontsize=14, fontweight='bold')
    axes[3].axis('off')

    # 5. All detected lines
    img_all_lines = draw_lines(
        img_array,
        results['all_lines'],
        color=(255, 0, 0),
        thickness=1
    )
    axes[4].imshow(img_all_lines)
    axes[4].set_title(
        f'All Detected Lines ({len(results["all_lines"])})',
        fontsize=14,
        fontweight='bold'
    )
    axes[4].axis('off')

    # 6. Filtered lines on objects
    img_filtered_lines = draw_lines(
        img_array,
        results['lines'],
        color=(0, 255, 0),
        thickness=2
    )
    axes[5].imshow(img_filtered_lines)
    axes[5].set_title(
        f'Object Lines ({len(results["lines"])})',
        fontsize=14,
        fontweight='bold'
    )
    axes[5].axis('off')

    # Add legend if class names provided
    if class_names is not None:
        unique_classes = np.unique(results['seg_map'])
        patches = []
        for cls in unique_classes:
            if cls in class_names:
                color = np.array(plt.get_cmap('tab20')(cls)[:3])
                patches.append(mpatches.Patch(color=color, label=class_names[cls]))
        if patches:
            axes[1].legend(
                handles=patches,
                loc='center left',
                bbox_to_anchor=(1, 0.5),
                fontsize=10
            )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    return fig


def create_per_class_figure(
    image: Union[Image.Image, np.ndarray],
    lines_per_class: Dict[int, np.ndarray],
    class_names: Optional[Dict[int, str]] = None,
    class_colors: Optional[Dict[int, tuple]] = None,
    figsize: tuple = (20, 10),
    save_path: Optional[str] = None,
):
    """
    Create a figure showing lines for each class separately.

    Args:
        image: Input image (PIL Image or numpy array)
        lines_per_class: Dictionary mapping class index to line segments
        class_names: Optional dictionary mapping class indices to names
        class_colors: Optional dictionary mapping class indices to RGB colors
        figsize: Figure size (width, height) in inches
        save_path: If provided, save the figure to this path
    """
    # Convert to numpy array
    if isinstance(image, Image.Image):
        img_array = np.array(image)
    else:
        img_array = image

    # Determine number of classes
    num_classes = len(lines_per_class)

    # Calculate grid size
    ncols = min(4, num_classes + 1)
    nrows = (num_classes + 1 + ncols - 1) // ncols

    # Create figure
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    if nrows == 1:
        axes = axes.reshape(1, -1)

    # Flatten axes for easy indexing
    axes_flat = axes.flatten()

    # Default color palette
    if class_colors is None:
        default_colors = [
            (255, 0, 0),    # Red
            (0, 255, 0),    # Green
            (0, 0, 255),    # Blue
            (255, 255, 0),  # Yellow
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Cyan
            (255, 128, 0),  # Orange
            (128, 0, 255),  # Purple
        ]
        class_colors = {
            cls: default_colors[i % len(default_colors)]
            for i, cls in enumerate(sorted(lines_per_class.keys()))
        }

    # Plot original image with all lines
    img_all = draw_lines_per_class(
        img_array,
        lines_per_class,
        class_colors,
        thickness=2
    )
    axes_flat[0].imshow(img_all)
    total_lines = sum(len(lines) for lines in lines_per_class.values())
    axes_flat[0].set_title(
        f'All Classes ({total_lines} lines)',
        fontsize=14,
        fontweight='bold'
    )
    axes_flat[0].axis('off')

    # Plot each class separately
    for i, (cls, lines) in enumerate(sorted(lines_per_class.items()), start=1):
        img_cls = draw_lines(
            img_array,
            lines,
            color=class_colors[cls],
            thickness=2
        )
        axes_flat[i].imshow(img_cls)

        class_name = class_names.get(cls, f'Class {cls}') if class_names else f'Class {cls}'
        axes_flat[i].set_title(
            f'{class_name} ({len(lines)} lines)',
            fontsize=12,
            fontweight='bold'
        )
        axes_flat[i].axis('off')

    # Hide unused subplots
    for i in range(num_classes + 1, len(axes_flat)):
        axes_flat[i].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    return fig


def save_lines_to_file(
    lines: np.ndarray,
    filepath: str,
    format: str = 'txt'
):
    """
    Save line segments to a file.

    Args:
        lines: Array of line segments, shape (N, 4) with format [x1, y1, x2, y2]
        filepath: Path to save the file
        format: File format ('txt', 'npy', 'csv')
    """
    if format == 'txt':
        np.savetxt(filepath, lines, fmt='%.2f', header='x1 y1 x2 y2')
    elif format == 'npy':
        np.save(filepath, lines)
    elif format == 'csv':
        np.savetxt(filepath, lines, fmt='%.2f', delimiter=',', header='x1,y1,x2,y2')
    else:
        raise ValueError(f"Unsupported format: {format}")

    print(f"Saved {len(lines)} lines to {filepath}")
