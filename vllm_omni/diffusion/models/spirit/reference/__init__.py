# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Spirit model code used by the vLLM-Omni pipeline.

The model implementation is derived from Spirit-v1.5 upstream (MIT License,
see LICENSE in this directory). Framework-specific loading and request
handling live in the parent package.
"""

from .modeling_spirit_vla import SpiritVLAConfig, SpiritVLAPolicy

__all__ = ["SpiritVLAConfig", "SpiritVLAPolicy"]
