# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest

from vllm_omni.diffusion.models.spirit.reference.utils.vlm_utils import _chat_token_ids

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_accepts_legacy_plain_token_list():
    tokenizer = SimpleNamespace(apply_chat_template=lambda conversation: [1, 2, 3])
    assert _chat_token_ids(tokenizer, []) == [1, 2, 3]


@pytest.mark.parametrize(
    "rendered",
    [
        {"input_ids": [4, 5, 6], "attention_mask": [1, 1, 1]},
        {"input_ids": [[4, 5, 6]], "attention_mask": [[1, 1, 1]]},
    ],
)
def test_extracts_flat_ids_from_current_chat_template_mapping(rendered):
    tokenizer = SimpleNamespace(apply_chat_template=lambda conversation: rendered)
    assert _chat_token_ids(tokenizer, []) == [4, 5, 6]


def test_rejects_mapping_without_input_ids():
    tokenizer = SimpleNamespace(apply_chat_template=lambda conversation: {"attention_mask": [1]})
    with pytest.raises(TypeError, match="without input_ids"):
        _chat_token_ids(tokenizer, [])
