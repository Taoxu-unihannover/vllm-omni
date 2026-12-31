# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.spirit.reference import qwen3_vl_numeric_compat

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_restore_reference_numeric_order_binds_only_policy_modules():
    class Placeholder:
        def forward(self):
            return "original"

    vision = Placeholder()
    rotary = Placeholder()
    qwen = SimpleNamespace(
        model=SimpleNamespace(
            visual=vision,
            language_model=SimpleNamespace(rotary_emb=rotary),
        )
    )

    qwen3_vl_numeric_compat.restore_qwen3_vl_reference_numeric_order(qwen)

    assert getattr(vision.forward, "__func__", None) is qwen3_vl_numeric_compat._legacy_vision_forward
    assert getattr(rotary.forward, "__func__", None) is qwen3_vl_numeric_compat._legacy_text_rotary_forward


def test_restore_rope_inv_freq_computes_on_cpu_and_copies_back():
    observed_devices = []

    class FakeRotary:
        rope_type = "default"
        config = SimpleNamespace()
        inv_freq = torch.tensor([9.0], dtype=torch.float32)
        original_inv_freq = torch.tensor([9.0], dtype=torch.float32)
        attention_scaling = 1.0

        @staticmethod
        def compute_default_rope_parameters(config):
            observed_devices.append(torch.empty(1).device.type)
            return torch.tensor([1.0 / 3.0], dtype=torch.float32), 2.0

    rotary = FakeRotary()
    with torch.device("meta"):
        qwen3_vl_numeric_compat._restore_rope_inv_freq(rotary)

    assert observed_devices == ["cpu"]
    torch.testing.assert_close(rotary.inv_freq, torch.tensor([1.0 / 3.0]), rtol=0, atol=0)
    torch.testing.assert_close(rotary.original_inv_freq, rotary.inv_freq, rtol=0, atol=0)
    assert rotary.attention_scaling == 2.0
