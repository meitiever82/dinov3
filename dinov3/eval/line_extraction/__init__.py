# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
Line feature extraction module for DINOv3.
Extracts line segments only from known objects using semantic segmentation.
"""

from .line_extractor import ObjectLineExtractor, LineExtractionConfig

__all__ = ["ObjectLineExtractor", "LineExtractionConfig"]
