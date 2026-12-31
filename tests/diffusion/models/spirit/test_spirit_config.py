# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest

from vllm_omni.diffusion.models.spirit.config import SpiritInferenceContract

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _config(**overrides):
    values = {
        "action_horizon": 60,
        "n_action_steps": 60,
        "action_dim": 14,
        "max_action_dim": 32,
        "max_state_dim": 32,
        "num_steps": 10,
        "action_feature": SimpleNamespace(shape=(14,)),
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_accepts_verified_spirit_contract():
    SpiritInferenceContract().validate_policy_config(_config())


@pytest.mark.parametrize(
    ("field", "value"),
    [("action_dim", 7), ("action_horizon", 50), ("max_action_dim", 14), ("num_steps", 4)],
)
def test_rejects_checkpoint_with_different_contract(field, value):
    with pytest.raises(ValueError, match=field):
        SpiritInferenceContract().validate_policy_config(_config(**{field: value}))


def test_rejects_different_action_feature_width():
    with pytest.raises(ValueError, match="action_feature.shape"):
        SpiritInferenceContract().validate_policy_config(_config(action_feature=SimpleNamespace(shape=(32,))))
