# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
Object-aware line feature extraction using DINOv3 segmentation.
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional, Union, Dict
import numpy as np
import cv2
import torch
from PIL import Image


@dataclass
class LineExtractionConfig:
    """Configuration for line extraction."""

    # LSD parameters
    lsd_scale: float = 0.8  # Scale factor for LSD
    lsd_sigma_scale: float = 0.6  # Gaussian filter sigma
    lsd_quant: float = 2.0  # Bound to quantization error on gradient norm
    lsd_ang_th: float = 22.5  # Gradient angle tolerance in degrees
    lsd_log_eps: float = 0.0  # Detection threshold
    lsd_density_th: float = 0.7  # Minimal density of region points
    lsd_n_bins: int = 1024  # Number of bins in pseudo-ordering

    # Object filtering parameters
    min_line_length: float = 10.0  # Minimum line length in pixels
    line_sample_points: int = 10  # Number of points to sample along line for mask checking
    mask_threshold: float = 0.5  # Minimum ratio of line points inside object mask

    # Segmentation parameters
    seg_resize: Optional[Tuple[int, int]] = None  # Resize image for segmentation (H, W)
    seg_confidence_threshold: float = 0.5  # Confidence threshold for segmentation


class ObjectLineExtractor:
    """
    Extract line features from known objects using DINOv3 segmentation.

    This class combines DINOv3's semantic segmentation capabilities with
    line segment detection to extract lines only from specified object classes.

    Example:
        >>> extractor = ObjectLineExtractor(segmentor_model)
        >>> image = Image.open("example.jpg")
        >>> lines = extractor.extract_lines(
        ...     image,
        ...     target_classes=['person', 'car']
        ... )
    """

    def __init__(
        self,
        segmentor_model: torch.nn.Module,
        config: Optional[LineExtractionConfig] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        """
        Initialize the line extractor.

        Args:
            segmentor_model: DINOv3 segmentation model (e.g., loaded via torch.hub)
            config: Configuration for line extraction
            device: Device to run the model on
        """
        self.segmentor = segmentor_model.to(device).eval()
        self.config = config or LineExtractionConfig()
        self.device = device

        # Initialize LSD detector
        self.lsd = cv2.createLineSegmentDetector(
            cv2.LSD_REFINE_STD,
            self.config.lsd_scale,
            self.config.lsd_sigma_scale,
            self.config.lsd_quant,
            self.config.lsd_ang_th,
            self.config.lsd_log_eps,
            self.config.lsd_density_th,
            self.config.lsd_n_bins,
        )

    @torch.no_grad()
    def segment_image(
        self,
        image: Union[Image.Image, np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Perform semantic segmentation on the image.

        Args:
            image: Input image (PIL Image or numpy array)

        Returns:
            Tuple of (segmentation_map, confidence_map)
            - segmentation_map: (H, W) array of class indices
            - confidence_map: (H, W) array of confidence scores
        """
        # Convert to PIL if needed
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)

        # Resize if specified
        original_size = image.size  # (W, H)
        if self.config.seg_resize is not None:
            # seg_resize is (H, W), PIL size is (W, H)
            image = image.resize(
                (self.config.seg_resize[1], self.config.seg_resize[0]),
                Image.BILINEAR
            )

        # Prepare input tensor
        img_tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).unsqueeze(0)
        img_tensor = img_tensor.float().to(self.device) / 255.0

        # Run segmentation
        output = self.segmentor(img_tensor)

        # Handle different output formats
        if isinstance(output, dict):
            logits = output.get('pred_logits', output.get('logits', None))
        else:
            logits = output

        if logits is None:
            raise ValueError("Could not extract logits from segmentation model output")

        # Get predictions
        probs = torch.softmax(logits, dim=1)
        confidence, seg_map = torch.max(probs, dim=1)

        # Convert to numpy
        seg_map = seg_map.squeeze().cpu().numpy()
        confidence = confidence.squeeze().cpu().numpy()

        # Resize back to original size if needed
        if self.config.seg_resize is not None:
            seg_map = cv2.resize(
                seg_map.astype(np.float32),
                original_size,
                interpolation=cv2.INTER_NEAREST
            ).astype(np.int32)
            confidence = cv2.resize(
                confidence,
                original_size,
                interpolation=cv2.INTER_LINEAR
            )

        return seg_map, confidence

    def detect_lines(self, image: Union[Image.Image, np.ndarray]) -> np.ndarray:
        """
        Detect line segments in the image using LSD.

        Args:
            image: Input image (PIL Image or numpy array)

        Returns:
            Array of line segments, shape (N, 4) with format [x1, y1, x2, y2]
        """
        # Convert to grayscale numpy array
        if isinstance(image, Image.Image):
            gray = np.array(image.convert('L'))
        else:
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                gray = image

        # Detect lines
        lines = self.lsd.detect(gray)[0]

        if lines is None:
            return np.array([]).reshape(0, 4)

        # Reshape from (N, 1, 4) to (N, 4)
        lines = lines.squeeze(1)

        return lines

    def filter_lines_by_mask(
        self,
        lines: np.ndarray,
        mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Filter line segments to keep only those on the object mask.

        Args:
            lines: Array of line segments, shape (N, 4) with format [x1, y1, x2, y2]
            mask: Binary mask of the object region (H, W)

        Returns:
            Tuple of (filtered_lines, coverage_ratios)
            - filtered_lines: Array of filtered line segments
            - coverage_ratios: Ratio of points on each line inside the mask
        """
        if len(lines) == 0:
            return lines, np.array([])

        filtered_lines = []
        coverage_ratios = []

        h, w = mask.shape

        for line in lines:
            x1, y1, x2, y2 = line

            # Check line length
            length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            if length < self.config.min_line_length:
                continue

            # Sample points along the line
            n_samples = self.config.line_sample_points
            t = np.linspace(0, 1, n_samples)
            x_samples = x1 + t * (x2 - x1)
            y_samples = y1 + t * (y2 - y1)

            # Convert to integer coordinates and clip to image bounds
            x_samples = np.clip(x_samples.astype(int), 0, w - 1)
            y_samples = np.clip(y_samples.astype(int), 0, h - 1)

            # Check how many points are inside the mask
            points_in_mask = mask[y_samples, x_samples].sum()
            coverage_ratio = points_in_mask / n_samples

            # Keep line if enough points are inside the mask
            if coverage_ratio >= self.config.mask_threshold:
                filtered_lines.append(line)
                coverage_ratios.append(coverage_ratio)

        if len(filtered_lines) == 0:
            return np.array([]).reshape(0, 4), np.array([])

        return np.array(filtered_lines), np.array(coverage_ratios)

    def create_class_mask(
        self,
        seg_map: np.ndarray,
        confidence: np.ndarray,
        target_classes: Union[List[int], int],
    ) -> np.ndarray:
        """
        Create a binary mask for target object classes.

        Args:
            seg_map: Segmentation map with class indices (H, W)
            confidence: Confidence scores (H, W)
            target_classes: List of class indices or single class index

        Returns:
            Binary mask (H, W) where 1 indicates target object pixels
        """
        if isinstance(target_classes, int):
            target_classes = [target_classes]

        # Create mask for target classes
        mask = np.zeros_like(seg_map, dtype=bool)
        for cls in target_classes:
            mask |= (seg_map == cls)

        # Apply confidence threshold
        mask &= (confidence >= self.config.seg_confidence_threshold)

        return mask.astype(np.uint8)

    def extract_lines(
        self,
        image: Union[Image.Image, np.ndarray],
        target_classes: Union[List[int], int, None] = None,
        return_intermediate: bool = False,
    ) -> Union[np.ndarray, Dict]:
        """
        Extract line segments from specified object classes.

        Args:
            image: Input image (PIL Image or numpy array)
            target_classes: List of class indices to extract lines from.
                          If None, extracts from all non-background classes.
            return_intermediate: If True, return intermediate results (seg_map, mask, etc.)

        Returns:
            If return_intermediate is False:
                Array of line segments, shape (N, 4) with format [x1, y1, x2, y2]
            If return_intermediate is True:
                Dictionary containing:
                    - 'lines': Array of filtered line segments
                    - 'all_lines': Array of all detected lines before filtering
                    - 'seg_map': Segmentation map
                    - 'confidence': Confidence map
                    - 'mask': Binary mask of target objects
                    - 'coverage_ratios': Coverage ratio for each filtered line
        """
        # Convert to numpy array for consistency
        if isinstance(image, Image.Image):
            img_array = np.array(image)
        else:
            img_array = image

        # Perform segmentation
        seg_map, confidence = self.segment_image(image)

        # Create object mask
        if target_classes is None:
            # Use all non-background classes (assume class 0 is background)
            unique_classes = np.unique(seg_map)
            target_classes = [c for c in unique_classes if c > 0]

        mask = self.create_class_mask(seg_map, confidence, target_classes)

        # Detect all lines
        all_lines = self.detect_lines(img_array)

        # Filter lines by object mask
        filtered_lines, coverage_ratios = self.filter_lines_by_mask(all_lines, mask)

        if return_intermediate:
            return {
                'lines': filtered_lines,
                'all_lines': all_lines,
                'seg_map': seg_map,
                'confidence': confidence,
                'mask': mask,
                'coverage_ratios': coverage_ratios,
            }

        return filtered_lines

    def extract_lines_per_class(
        self,
        image: Union[Image.Image, np.ndarray],
        target_classes: Union[List[int], None] = None,
    ) -> Dict[int, np.ndarray]:
        """
        Extract line segments separately for each object class.

        Args:
            image: Input image (PIL Image or numpy array)
            target_classes: List of class indices. If None, uses all non-background classes.

        Returns:
            Dictionary mapping class index to array of line segments
        """
        # Convert to numpy array for consistency
        if isinstance(image, Image.Image):
            img_array = np.array(image)
        else:
            img_array = image

        # Perform segmentation once
        seg_map, confidence = self.segment_image(image)

        # Determine target classes
        if target_classes is None:
            unique_classes = np.unique(seg_map)
            target_classes = [c for c in unique_classes if c > 0]

        # Detect all lines once
        all_lines = self.detect_lines(img_array)

        # Extract lines for each class separately
        lines_per_class = {}
        for cls in target_classes:
            mask = self.create_class_mask(seg_map, confidence, cls)
            filtered_lines, _ = self.filter_lines_by_mask(all_lines, mask)
            lines_per_class[cls] = filtered_lines

        return lines_per_class
