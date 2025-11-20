#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
Example script for extracting line features from known objects using DINOv3.

This script demonstrates how to:
1. Load a DINOv3 segmentation model
2. Extract line segments only from specified object classes
3. Visualize the results

Usage:
    python examples/line_extraction_example.py --image path/to/image.jpg
"""

import argparse
import sys
from pathlib import Path

# Add dinov3 to path
repo_dir = Path(__file__).parent.parent
sys.path.insert(0, str(repo_dir))

import torch
from PIL import Image
import matplotlib.pyplot as plt

from dinov3.eval.line_extraction import ObjectLineExtractor, LineExtractionConfig
from dinov3.eval.line_extraction.visualization import (
    create_comparison_figure,
    create_per_class_figure,
    save_lines_to_file,
)


# ADE20K class names (first 20 common classes)
ADE20K_CLASSES = {
    0: 'background',
    1: 'wall',
    2: 'building',
    3: 'sky',
    4: 'floor',
    5: 'tree',
    6: 'ceiling',
    7: 'road',
    8: 'bed',
    9: 'windowpane',
    10: 'grass',
    11: 'cabinet',
    12: 'sidewalk',
    13: 'person',
    14: 'earth',
    15: 'door',
    16: 'table',
    17: 'mountain',
    18: 'plant',
    19: 'curtain',
    20: 'chair',
}


def parse_args():
    parser = argparse.ArgumentParser(
        description='Extract line features from known objects using DINOv3'
    )
    parser.add_argument(
        '--image',
        type=str,
        required=True,
        help='Path to input image'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='dinov3_vits16_ade20k_linear',
        choices=[
            'dinov3_vits16_ade20k_linear',
            'dinov3_vitb16_ade20k_linear',
            'dinov3_vitl16_ade20k_linear',
            'dinov3_vitg16_ade20k_linear',
        ],
        help='DINOv3 segmentation model to use'
    )
    parser.add_argument(
        '--classes',
        type=int,
        nargs='+',
        default=None,
        help='Target class indices (e.g., --classes 1 2 5). If not specified, uses all classes.'
    )
    parser.add_argument(
        '--min-line-length',
        type=float,
        default=10.0,
        help='Minimum line length in pixels (default: 10.0)'
    )
    parser.add_argument(
        '--mask-threshold',
        type=float,
        default=0.5,
        help='Minimum ratio of line points inside object mask (default: 0.5)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='output',
        help='Directory to save output files (default: output)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device to run on (default: cuda if available, else cpu)'
    )
    parser.add_argument(
        '--no-viz',
        action='store_true',
        help='Skip visualization and only save line coordinates'
    )
    parser.add_argument(
        '--per-class',
        action='store_true',
        help='Extract and visualize lines separately for each class'
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("DINOv3 Object-Aware Line Feature Extraction")
    print("=" * 80)

    # Load image
    print(f"\n[1/4] Loading image: {args.image}")
    image = Image.open(args.image).convert('RGB')
    print(f"        Image size: {image.size[0]}x{image.size[1]}")

    # Load segmentation model
    print(f"\n[2/4] Loading DINOv3 model: {args.model}")
    print(f"        Device: {args.device}")

    try:
        segmentor = torch.hub.load(
            str(repo_dir),
            args.model,
            source='local',
            pretrained=True
        )
    except Exception as e:
        print(f"        Error loading model: {e}")
        print(f"        Trying to load without pretrained weights...")
        segmentor = torch.hub.load(
            str(repo_dir),
            args.model,
            source='local',
            pretrained=False
        )

    # Create line extractor
    config = LineExtractionConfig(
        min_line_length=args.min_line_length,
        mask_threshold=args.mask_threshold,
    )

    extractor = ObjectLineExtractor(
        segmentor_model=segmentor,
        config=config,
        device=args.device
    )

    # Extract lines
    print(f"\n[3/4] Extracting line features")
    if args.classes:
        print(f"        Target classes: {args.classes}")
        class_names_str = ", ".join(
            ADE20K_CLASSES.get(c, f"Class {c}") for c in args.classes
        )
        print(f"        Class names: {class_names_str}")
    else:
        print(f"        Using all non-background classes")

    if args.per_class:
        print(f"        Mode: Per-class extraction")
        lines_per_class = extractor.extract_lines_per_class(
            image,
            target_classes=args.classes
        )

        total_lines = sum(len(lines) for lines in lines_per_class.values())
        print(f"\n        Results:")
        print(f"        Total lines extracted: {total_lines}")
        for cls, lines in sorted(lines_per_class.items()):
            class_name = ADE20K_CLASSES.get(cls, f"Class {cls}")
            print(f"          {class_name} (class {cls}): {len(lines)} lines")

        # Save lines for each class
        for cls, lines in lines_per_class.items():
            class_name = ADE20K_CLASSES.get(cls, f"class_{cls}")
            output_file = output_dir / f"lines_{class_name}.txt"
            save_lines_to_file(lines, str(output_file), format='txt')

        # Visualize
        if not args.no_viz:
            print(f"\n[4/4] Creating visualization")
            fig = create_per_class_figure(
                image,
                lines_per_class,
                class_names=ADE20K_CLASSES,
                save_path=str(output_dir / 'lines_per_class.png')
            )
            plt.show()

    else:
        print(f"        Mode: Combined extraction")
        results = extractor.extract_lines(
            image,
            target_classes=args.classes,
            return_intermediate=True
        )

        print(f"\n        Results:")
        print(f"        All detected lines: {len(results['all_lines'])}")
        print(f"        Lines on target objects: {len(results['lines'])}")
        if len(results['lines']) > 0:
            print(f"        Average coverage ratio: {results['coverage_ratios'].mean():.2f}")

        # Save lines
        output_file = output_dir / 'lines.txt'
        save_lines_to_file(results['lines'], str(output_file), format='txt')

        # Visualize
        if not args.no_viz:
            print(f"\n[4/4] Creating visualization")
            fig = create_comparison_figure(
                image,
                results,
                class_names=ADE20K_CLASSES,
                save_path=str(output_dir / 'comparison.png')
            )
            plt.show()

    print(f"\n{'=' * 80}")
    print(f"Done! Results saved to: {output_dir}")
    print(f"{'=' * 80}\n")


if __name__ == '__main__':
    main()
