# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Inference helpers copied from Spirit-v1.5 upstream."""

from .normalization import (
    FeatureType,
    NormalizationMode,
    PolicyFeature,
    build_norm_state,
    no_stats_error_str,
)
from .sampling import sample_noise, sample_time
from .tensor_ops import pad_and_cat, pad_vector
from .vlm_utils import get_rope_index_3, get_user_prompt, preprocess_qwen_visual

__all__ = [
    "FeatureType",
    "NormalizationMode",
    "PolicyFeature",
    "build_norm_state",
    "get_rope_index_3",
    "get_user_prompt",
    "no_stats_error_str",
    "pad_and_cat",
    "pad_vector",
    "preprocess_qwen_visual",
    "sample_noise",
    "sample_time",
]
