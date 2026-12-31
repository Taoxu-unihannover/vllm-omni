# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Inference contract for the Spirit-v1.5 base checkpoint."""

from dataclasses import dataclass

CAMERA_KEYS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)
STATE_KEY = "observation.state"


@dataclass(frozen=True)
class SpiritInferenceContract:
    """Shape and sampling values frozen by the first adapted checkpoint."""

    action_horizon: int = 60
    action_dim: int = 14
    max_action_dim: int = 32
    max_state_dim: int = 32
    state_dim: int = 14
    camera_shape: tuple[int, int, int] = (3, 240, 320)
    num_steps: int = 10

    def validate_policy_config(self, config) -> None:
        expected = {
            "action_horizon": self.action_horizon,
            "n_action_steps": self.action_horizon,
            "action_dim": self.action_dim,
            "max_action_dim": self.max_action_dim,
            "max_state_dim": self.max_state_dim,
            "num_steps": self.num_steps,
        }
        mismatches = []
        for name, value in expected.items():
            actual = getattr(config, name, None)
            if isinstance(actual, bool) or not isinstance(actual, int) or actual != value:
                mismatches.append(f"{name}={actual!r} (expected {value})")
        action_shape = tuple(config.action_feature.shape)
        if action_shape != (self.action_dim,):
            mismatches.append(f"action_feature.shape={action_shape!r} (expected {(self.action_dim,)})")
        if mismatches:
            raise ValueError("Unsupported Spirit checkpoint config: " + ", ".join(mismatches))
