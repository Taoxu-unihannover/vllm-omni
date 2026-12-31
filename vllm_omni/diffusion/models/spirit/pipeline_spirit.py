# SPDX-License-Identifier: Apache-2.0
"""Spirit-v1.5 flow-matching action pipeline for vLLM-Omni."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.models.pi.common import pipeline as pipeline_helpers
from vllm_omni.diffusion.models.spirit.config import CAMERA_KEYS, STATE_KEY, SpiritInferenceContract
from vllm_omni.diffusion.models.spirit.reference import SpiritVLAPolicy
from vllm_omni.diffusion.request import DUMMY_DIFFUSION_REQUEST_ID, OmniDiffusionRequest

SUPPORTED_DTYPES = (torch.float32, torch.bfloat16)
_spirit_post_process = pipeline_helpers.identity_post_process


def get_spirit_post_process_func(od_config):
    del od_config
    return _spirit_post_process


class SpiritPipeline(nn.Module):
    """Load one local Spirit checkpoint and return a raw float32 action chunk.

    ``extra_args['robot_obs']`` carries the three named camera tensors, state,
    task and robot type. An optional ``extra_args['noise']`` fixes the initial
    noise and has shape (1, 60, 32). The returned action array has shape
    (60, 14) and remains unnormalized, matching ``SpiritVLAPolicy.select_action``.
    """

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = ""):
        super().__init__()
        self.od_config = od_config
        self.prefix = prefix
        self.model_dir = self._resolve_checkpoint(od_config.model)
        self.backbone_dir = self._resolve_backbone(od_config)
        self._torch_dtype = self._resolve_dtype(od_config)
        self._device = self._resolve_device()
        self.contract = SpiritInferenceContract()
        self.model = self._initialize_model()

    @staticmethod
    def _resolve_checkpoint(model: str | None) -> Path:
        if not model:
            raise ValueError("SpiritPipeline requires od_config.model to be a local checkpoint directory")
        path = Path(model).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"Spirit checkpoint directory does not exist: {path}")
        for name in ("config.json", "model.safetensors"):
            if not (path / name).is_file():
                raise FileNotFoundError(f"Spirit checkpoint is missing {name}: {path}")
        return path

    @staticmethod
    def _resolve_backbone(od_config: OmniDiffusionConfig) -> Path:
        args = od_config.custom_pipeline_args or {}
        backbone = args.get("backbone")
        if not backbone:
            raise ValueError("custom_pipeline_args['backbone'] must name the local Qwen3-VL backbone directory")
        path = Path(backbone).expanduser().resolve()
        if not (path / "config.json").is_file():
            raise FileNotFoundError(f"Qwen3-VL backbone config.json not found: {path}")
        return path

    @staticmethod
    def _resolve_dtype(od_config: OmniDiffusionConfig) -> torch.dtype:
        configured = od_config.dtype
        resolved = configured if isinstance(configured, torch.dtype) else getattr(
            torch, str(configured).split(".")[-1], None
        )
        if resolved not in SUPPORTED_DTYPES:
            raise ValueError(f"Unsupported Spirit autocast dtype: {configured!r}")
        return resolved

    @staticmethod
    def _resolve_device() -> torch.device:
        device = pipeline_helpers.resolve_device()
        if device.type == "npu" and not hasattr(torch, "npu"):
            try:
                import torch_npu  # noqa: F401
            except ImportError as exc:
                raise RuntimeError("SpiritPipeline selected NPU but torch_npu is unavailable") from exc
        if device.type == "npu" and not torch.npu.is_available():
            raise RuntimeError("SpiritPipeline selected NPU but no NPU is available")
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("SpiritPipeline selected CUDA but no CUDA device is available")
        return device

    def _initialize_model(self) -> SpiritVLAPolicy:
        policy = SpiritVLAPolicy.from_pretrained(
            str(self.model_dir),
            strict=True,
            train=False,
            backbone_path=str(self.backbone_dir),
        )
        self.contract.validate_policy_config(policy.config)
        # Diffusion model loading runs under a default dtype taken from the
        # deploy config. Some submodules allocate during construction and would
        # otherwise become bf16 before the fp32 checkpoint is loaded.
        return policy.float().to(self._device).eval()

    def load_weights(self, weights=()):
        """The policy loader restores the complete safetensors checkpoint itself."""
        for _ in weights:
            pass
        return None

    def _as_tensor(self, value, name: str) -> torch.Tensor:
        array = np.ascontiguousarray(value, dtype=np.float32) if isinstance(value, np.ndarray) else value
        if not isinstance(array, (torch.Tensor, np.ndarray)):
            raise TypeError(f"{name} must be an array or tensor")
        return torch.as_tensor(array, device=self._device, dtype=torch.float32)

    @staticmethod
    def _one_string(value, name: str) -> list[str]:
        if isinstance(value, str):
            return [value]
        if isinstance(value, (list, tuple)) and len(value) == 1 and isinstance(value[0], str):
            return list(value)
        raise ValueError(f"{name} must be one string or a one-element list of strings")

    def _prepare_request(self, extra_args: dict) -> tuple[dict, torch.Tensor | None]:
        robot_obs = extra_args.get("robot_obs")
        if not isinstance(robot_obs, dict):
            raise TypeError("extra_args['robot_obs'] must be a dictionary")
        batch = {}
        for key in CAMERA_KEYS:
            if key not in robot_obs:
                raise ValueError(f"robot_obs is missing {key}")
            image = self._as_tensor(robot_obs[key], key)
            if tuple(image.shape) != (1, *self.contract.camera_shape):
                raise ValueError(
                    f"image tensor shape {tuple(image.shape)} != {(1, *self.contract.camera_shape)}"
                )
            if not bool(torch.isfinite(image).all()):
                raise ValueError(f"{key} contains non-finite values")
            batch[key] = image
        if STATE_KEY not in robot_obs:
            raise ValueError(f"robot_obs is missing {STATE_KEY}")
        state = self._as_tensor(robot_obs[STATE_KEY], STATE_KEY)
        if state.ndim == 2:
            expected = (1, self.contract.state_dim)
        else:
            expected = (1, 1, self.contract.state_dim)
        if tuple(state.shape) != expected:
            raise ValueError(
                f"state tensor shape {tuple(state.shape)} is not {expected} or {(1, self.contract.state_dim)}"
            )
        if not bool(torch.isfinite(state).all()):
            raise ValueError("observation.state contains non-finite values")
        batch[STATE_KEY] = state
        for name in ("task", "robot_type"):
            if name not in robot_obs:
                raise ValueError(f"robot_obs is missing {name}")
            batch[name] = self._one_string(robot_obs[name], name)

        noise = extra_args.get("noise")
        if noise is None:
            return batch, None
        noise = self._as_tensor(noise, "noise")
        expected_noise = (1, self.contract.action_horizon, self.contract.max_action_dim)
        if tuple(noise.shape) != expected_noise:
            raise ValueError(f"noise tensor shape {tuple(noise.shape)} != {expected_noise}")
        if not bool(torch.isfinite(noise).all()):
            raise ValueError("noise contains non-finite values")
        return batch, noise

    @torch.inference_mode()
    def forward(self, req: OmniDiffusionRequest, **kwargs) -> DiffusionOutput:
        del kwargs
        extra_args = getattr(req.sampling_params, "extra_args", None) or {}
        robot_obs = extra_args.get("robot_obs")
        if robot_obs is None and getattr(req, "request_id", None) == DUMMY_DIFFUSION_REQUEST_ID:
            # DiffusionEngine submits an observation-free request during startup
            # warmup, mirroring the other action-policy pipelines.
            return DiffusionOutput(
                output={
                    "actions": np.zeros(
                        (self.contract.action_horizon, self.contract.action_dim), dtype=np.float32
                    )
                }
            )
        if robot_obs is None:
            return DiffusionOutput(error="SpiritPipeline.forward requires sampling_params.extra_args['robot_obs'].")
        requested_steps = pipeline_helpers.resolve_num_inference_steps(req.sampling_params)
        if requested_steps is not None and requested_steps != self.contract.num_steps:
            raise ValueError(
                f"Spirit checkpoint uses {self.contract.num_steps} denoising steps, got {requested_steps}"
            )
        batch, noise = self._prepare_request(extra_args)
        # The Ascend diffusion worker keeps the process default dtype at the
        # deploy dtype. Explicit autocast controls matmul/linear inputs; keeping
        # the unrelated process default at float32 matches the standalone
        # pipeline and avoids rounding transient tensors before autocast.
        previous_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
        try:
            if self._torch_dtype == torch.bfloat16:
                with torch.autocast(device_type=self._device.type, dtype=self._torch_dtype):
                    actions = self.model.select_action(batch, noise=noise)
            else:
                actions = self.model.select_action(batch, noise=noise)
        finally:
            torch.set_default_dtype(previous_dtype)
        if tuple(actions.shape) != (1, self.contract.action_horizon, self.contract.action_dim):
            raise RuntimeError(f"Spirit policy returned unexpected action shape {tuple(actions.shape)}")
        if not bool(torch.isfinite(actions).all()):
            raise RuntimeError("Spirit policy returned non-finite actions")
        result = actions.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
        return DiffusionOutput(output={"actions": result[0]})
