# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_omni.diffusion.models.spirit.config import CAMERA_KEYS, STATE_KEY, SpiritInferenceContract
from vllm_omni.diffusion.models.spirit.pipeline_spirit import SpiritPipeline
from vllm_omni.diffusion.request import DUMMY_DIFFUSION_REQUEST_ID
from vllm_omni.diffusion.utils.hf_utils import resolve_native_diffusion_model_class

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _SpyPolicy:
    def __init__(self, *, dtype=torch.float32, nonfinite=False):
        self.calls = []
        self.dtype = dtype
        self.nonfinite = nonfinite

    def select_action(self, batch, *, noise):
        self.calls.append((batch, noise))
        actions = torch.arange(60 * 14, dtype=torch.float32).reshape(1, 60, 14).to(self.dtype)
        if self.nonfinite:
            actions[0, 0, 0] = float("nan")
        return actions


def _pipeline(dtype=torch.float32, *, nonfinite=False):
    pipeline = object.__new__(SpiritPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._device = torch.device("cpu")
    pipeline._torch_dtype = dtype
    pipeline.contract = SpiritInferenceContract()
    pipeline.model = _SpyPolicy(dtype=dtype, nonfinite=nonfinite)
    return pipeline


def _request(extra_args, *, steps=10, request_id=None):
    return SimpleNamespace(
        sampling_params=SimpleNamespace(num_inference_steps=steps, extra_args=extra_args),
        request_id=request_id,
    )


def _observation():
    return {
        **{key: np.zeros((1, 3, 240, 320), dtype=np.float32) for key in CAMERA_KEYS},
        STATE_KEY: np.zeros((1, 14), dtype=np.float32),
        "task": "place all the clutter on the desk into the white box",
        "robot_type": "Franka",
    }


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_returns_float32_chunk_and_preserves_fixed_noise(dtype):
    pipeline = _pipeline(dtype)
    noise = torch.arange(60 * 32, dtype=torch.float32).reshape(1, 60, 32) / 100
    before = noise.clone()
    output = pipeline.forward(_request({"robot_obs": _observation(), "noise": noise}))

    assert len(pipeline.model.calls) == 1
    assert output.output["actions"].shape == (60, 14)
    assert output.output["actions"].dtype == np.float32
    expected = torch.arange(60 * 14, dtype=torch.float32).to(dtype).float().reshape(60, 14).numpy()
    np.testing.assert_array_equal(output.output["actions"], expected)
    torch.testing.assert_close(noise, before, rtol=0, atol=0)
    assert pipeline.model.calls[0][0][STATE_KEY].shape == (1, 14)
    assert pipeline.model.calls[0][0]["task"] == [_observation()["task"]]


def test_missing_observation_returns_error_without_calling_policy():
    pipeline = _pipeline()
    output = pipeline.forward(_request({}))
    assert "robot_obs" in output.error
    assert pipeline.model.calls == []


def test_engine_dummy_warmup_returns_zeros_without_calling_policy():
    pipeline = _pipeline()
    output = pipeline.forward(_request({}, steps=2, request_id=DUMMY_DIFFUSION_REQUEST_ID))
    assert output.error is None
    assert output.output["actions"].shape == (60, 14)
    np.testing.assert_array_equal(output.output["actions"], 0)
    assert pipeline.model.calls == []


def test_rejects_changed_sampling_steps_before_policy_call():
    with pytest.raises(ValueError, match="10 denoising steps"):
        _pipeline().forward(_request({"robot_obs": _observation()}, steps=4))


def test_rejects_missing_camera_before_policy_call():
    observation = _observation()
    observation.pop(CAMERA_KEYS[1])
    with pytest.raises(ValueError, match=CAMERA_KEYS[1]):
        _pipeline().forward(_request({"robot_obs": observation}))


def test_rejects_nonfinite_policy_output():
    with pytest.raises(RuntimeError, match="non-finite actions"):
        _pipeline(nonfinite=True).forward(_request({"robot_obs": _observation()}))


def test_sequential_requests_preserve_sample_identity():
    pipeline = _pipeline()
    first = _observation()
    second = _observation()
    first[STATE_KEY][0, 0] = 1.0
    second[STATE_KEY][0, 0] = 2.0

    first_output = pipeline.forward(_request({"robot_obs": first}))
    pipeline.forward(_request({"robot_obs": second}))
    repeated_output = pipeline.forward(_request({"robot_obs": first}))

    recorded_states = [float(call[0][STATE_KEY][0, 0]) for call in pipeline.model.calls]
    assert recorded_states == [1.0, 2.0, 1.0]
    np.testing.assert_array_equal(first_output.output["actions"], repeated_output.output["actions"])


def test_forward_uses_float32_default_dtype_under_worker_default(monkeypatch):
    pipeline = _pipeline(torch.bfloat16)
    pipeline.model.default_dtypes = []
    original_select_action = pipeline.model.select_action

    def record_select_action(batch, *, noise):
        pipeline.model.default_dtypes.append(torch.get_default_dtype())
        return original_select_action(batch, noise=noise)

    monkeypatch.setattr(pipeline.model, "select_action", record_select_action)
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        pipeline.forward(_request({"robot_obs": _observation()}))
        assert torch.get_default_dtype() == torch.bfloat16
    finally:
        torch.set_default_dtype(previous)

    assert pipeline.model.default_dtypes == [torch.float32]


def test_resolves_native_spirit_checkpoint(tmp_path):
    config = {
        "type": "spirit_vla",
        "input_features": {"observation.state": {"type": "STATE", "shape": [14]}},
        "output_features": {"action": {"type": "ACTION", "shape": [14]}},
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    assert resolve_native_diffusion_model_class(str(tmp_path)) == "SpiritPipeline"


def test_initialize_model_restores_float32_after_loader_dtype(monkeypatch):
    from vllm_omni.diffusion.models.spirit import pipeline_spirit

    class _Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))
            self.config = SimpleNamespace(
                action_horizon=60,
                n_action_steps=60,
                action_dim=14,
                max_action_dim=32,
                max_state_dim=32,
                num_steps=10,
                action_feature=SimpleNamespace(shape=(14,)),
            )

    monkeypatch.setattr(
        pipeline_spirit.SpiritVLAPolicy,
        "from_pretrained",
        classmethod(lambda cls, *args, **kwargs: _Policy()),
    )
    pipeline = object.__new__(SpiritPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.model_dir = "unused"
    pipeline.backbone_dir = "unused"
    pipeline._device = torch.device("cpu")
    pipeline.contract = SpiritInferenceContract()

    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        policy = pipeline._initialize_model()
    finally:
        torch.set_default_dtype(previous)
    assert policy.weight.dtype == torch.float32


def test_from_pretrained_converts_before_loading_weights(monkeypatch, tmp_path):
    from vllm_omni.diffusion.models.spirit.reference import modeling_spirit_vla

    class _Policy(modeling_spirit_vla.SpiritVLAPolicy):
        def __init__(self, config):
            torch.nn.Module.__init__(self)
            self.config = config
            self.construction_default_dtype = torch.get_default_dtype()
            self.weight = torch.nn.Parameter(torch.ones(1))
            self.register_buffer("generated_buffer", torch.empty(1).fill_(1.0 / 3.0), persistent=False)
            self.loaded_dtype = None

        def load_state_dict(self, state_dict, strict):
            self.loaded_dtype = self.weight.dtype
            return super().load_state_dict(state_dict, strict=strict)

    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"stub")
    monkeypatch.setattr(
        modeling_spirit_vla,
        "safe_load_file",
        lambda *args, **kwargs: {"weight": torch.tensor([3.0], dtype=torch.float32)},
    )
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        policy = _Policy.from_pretrained(str(tmp_path))
        assert torch.get_default_dtype() == torch.bfloat16
    finally:
        torch.set_default_dtype(previous)

    assert policy.loaded_dtype == torch.float32
    assert policy.weight.dtype == torch.float32
    assert policy.weight.item() == 3.0
    assert policy.construction_default_dtype == torch.float32
    torch.testing.assert_close(
        policy.generated_buffer,
        torch.tensor([1.0 / 3.0], dtype=torch.float32),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("as_tensor", [False, True])
def test_uint8_camera_preserves_pixel_values(as_tensor):
    pipeline = _pipeline()
    obs = _observation()
    image = np.zeros_like(obs[CAMERA_KEYS[0]], dtype=np.uint8)
    image[0, 0, 0, :256] = np.arange(256, dtype=np.uint8)
    obs[CAMERA_KEYS[0]] = torch.from_numpy(image) if as_tensor else image
    pipeline.forward(_request({"robot_obs": obs}))
    pixels = pipeline.model.calls[0][0][CAMERA_KEYS[0]]
    assert pixels.dtype == torch.float32
    np.testing.assert_array_equal((pixels.numpy() * 255).astype(np.uint8), image)


@pytest.mark.parametrize("value", [-0.01, 1.01, float("nan"), float("inf")])
def test_invalid_float_camera_rejected_before_inference(value):
    pipeline = _pipeline()
    obs = _observation()
    obs[CAMERA_KEYS[1]][0, 0, 0, 0] = value
    with pytest.raises(ValueError, match="finite RGB"):
        pipeline.forward(_request({"robot_obs": obs}))
    assert not pipeline.model.calls


def test_tokenizer_disallows_custom_code(monkeypatch, tmp_path):
    from vllm_omni.diffusion.models.spirit.reference import modeling_spirit_vla as spirit

    def check_trust(path, *, trust_remote_code, **kwargs):
        assert trust_remote_code is False
        raise ValueError("custom tokenizer refused")

    monkeypatch.setattr(spirit.AutoTokenizer, "from_pretrained", check_trust)
    with pytest.raises(ValueError, match="custom tokenizer refused"):
        spirit.SpiritVLAPolicy(spirit.SpiritVLAConfig(backbone=str(tmp_path)))


@pytest.mark.parametrize("model_type", ["other", "spirit_vla"])
def test_non_spirit_checkpoint_falls_through(tmp_path, monkeypatch, model_type):
    from vllm_omni.diffusion.models.video_depth_anything import checkpoints

    config = {"type": model_type, "input_features": {"observation.state": {}}}
    if model_type == "other":
        config["output_features"] = {"action": {}}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(checkpoints, "resolve_checkpoint", lambda path: path)
    assert resolve_native_diffusion_model_class(str(tmp_path)) == "VideoDepthAnythingPipeline"
