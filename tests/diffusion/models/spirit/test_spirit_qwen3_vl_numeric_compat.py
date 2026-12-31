from types import SimpleNamespace

from vllm_omni.diffusion.models.spirit.reference import qwen3_vl_numeric_compat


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

    assert vision.forward.__func__ is qwen3_vl_numeric_compat._legacy_vision_forward
    assert rotary.forward.__func__ is qwen3_vl_numeric_compat._legacy_text_rotary_forward
