# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Qwen3-VL arithmetic compatibility for Spirit's pinned checkpoints."""

from types import MethodType

import torch


def _fast_pos_embed_interpolate(module, grid_thw):
    """Resample the learned position grid in the reference checkpoint's order."""
    grid_ts, grid_hs, grid_ws = grid_thw[:, 0], grid_thw[:, 1], grid_thw[:, 2]
    idx_list = [[] for _ in range(4)]
    weight_list = [[] for _ in range(4)]
    for t, h, w in zip(grid_ts, grid_hs, grid_ws):
        h_idxs = torch.linspace(0, module.num_grid_per_side - 1, h)
        w_idxs = torch.linspace(0, module.num_grid_per_side - 1, w)
        h_idxs_floor = h_idxs.int()
        w_idxs_floor = w_idxs.int()
        h_idxs_ceil = (h_idxs.int() + 1).clip(max=module.num_grid_per_side - 1)
        w_idxs_ceil = (w_idxs.int() + 1).clip(max=module.num_grid_per_side - 1)
        dh = h_idxs - h_idxs_floor
        dw = w_idxs - w_idxs_floor
        base_h = h_idxs_floor * module.num_grid_per_side
        base_h_ceil = h_idxs_ceil * module.num_grid_per_side
        indices = [
            (base_h[None].T + w_idxs_floor[None]).flatten(),
            (base_h[None].T + w_idxs_ceil[None]).flatten(),
            (base_h_ceil[None].T + w_idxs_floor[None]).flatten(),
            (base_h_ceil[None].T + w_idxs_ceil[None]).flatten(),
        ]
        weights = [
            ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
            ((1 - dh)[None].T * dw[None]).flatten(),
            (dh[None].T * (1 - dw)[None]).flatten(),
            (dh[None].T * dw[None]).flatten(),
        ]
        for i in range(4):
            idx_list[i].extend(indices[i].tolist())
            weight_list[i].extend(weights[i].tolist())

    idx_tensor = torch.tensor(idx_list, dtype=torch.long, device=module.pos_embed.weight.device)
    weight_tensor = torch.tensor(
        weight_list, dtype=module.pos_embed.weight.dtype, device=module.pos_embed.weight.device
    )
    pos_embeds = module.pos_embed(idx_tensor) * weight_tensor[:, :, None]
    patch_pos_embeds = pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]
    patch_pos_embeds = patch_pos_embeds.split([h * w for h, w in zip(grid_hs, grid_ws)])

    patch_pos_embeds_permute = []
    merge_size = module.config.spatial_merge_size
    for pos_embed, t, h, w in zip(patch_pos_embeds, grid_ts, grid_hs, grid_ws):
        pos_embed = pos_embed.repeat(t, 1)
        pos_embed = (
            pos_embed.view(t, h // merge_size, merge_size, w // merge_size, merge_size, -1)
            .permute(0, 1, 3, 2, 4, 5)
            .flatten(0, 4)
        )
        patch_pos_embeds_permute.append(pos_embed)
    return torch.cat(patch_pos_embeds_permute)


def _legacy_vision_forward(module, hidden_states, grid_thw, **kwargs):
    from transformers.models.qwen3_vl.modeling_qwen3_vl import (
        BaseModelOutputWithDeepstackFeatures,
    )

    merge_size = module.spatial_merge_size
    hidden_states = module.patch_embed(hidden_states)
    hidden_states = hidden_states + _fast_pos_embed_interpolate(module, grid_thw)

    max_hw = int(grid_thw[:, 1:].max().item())
    inv_freq = module.rotary_pos_emb.inv_freq
    seq = torch.arange(max_hw, device=inv_freq.device, dtype=inv_freq.dtype)
    freq_table = torch.outer(seq, inv_freq)
    device = freq_table.device
    total_tokens = int(torch.prod(grid_thw, dim=1).sum().item())
    pos_ids = torch.empty((total_tokens, 2), dtype=torch.long, device=device)
    offset = 0
    for num_frames, height, width in grid_thw:
        merged_h, merged_w = height // merge_size, width // merge_size
        block_rows = torch.arange(merged_h, device=device)
        block_cols = torch.arange(merged_w, device=device)
        intra_row = torch.arange(merge_size, device=device)
        intra_col = torch.arange(merge_size, device=device)
        row_idx = block_rows[:, None, None, None] * merge_size + intra_row[None, None, :, None]
        col_idx = block_cols[None, :, None, None] * merge_size + intra_col[None, None, None, :]
        row_idx = row_idx.expand(merged_h, merged_w, merge_size, merge_size).reshape(-1)
        col_idx = col_idx.expand(merged_h, merged_w, merge_size, merge_size).reshape(-1)
        coords = torch.stack((row_idx, col_idx), dim=-1)
        if num_frames > 1:
            coords = coords.repeat(num_frames, 1)
        num_tokens = coords.shape[0]
        pos_ids[offset : offset + num_tokens] = coords
        offset += num_tokens

    rotary_pos_emb = freq_table[pos_ids].flatten(1)
    seq_len, _ = hidden_states.size()
    hidden_states = hidden_states.reshape(seq_len, -1)
    rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
    emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
    position_embeddings = (emb.cos(), emb.sin())
    cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
        dim=0, dtype=torch.int32
    )
    cu_seqlens = torch.nn.functional.pad(cu_seqlens, (1, 0), value=0)

    deepstack_feature_lists = []
    for layer_num, block in enumerate(module.blocks):
        hidden_states = block(
            hidden_states,
            cu_seqlens=cu_seqlens,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        if layer_num in module.deepstack_visual_indexes:
            merger = module.deepstack_merger_list[module.deepstack_visual_indexes.index(layer_num)]
            deepstack_feature_lists.append(merger(hidden_states))
    return BaseModelOutputWithDeepstackFeatures(
        last_hidden_state=hidden_states,
        pooler_output=module.merger(hidden_states),
        deepstack_features=deepstack_feature_lists,
    )


@torch.no_grad()
def _legacy_text_rotary_forward(module, x, position_ids):
    if position_ids.ndim == 2:
        position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)
    inv_freq_expanded = module.inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1)
    position_ids_expanded = position_ids[:, :, None, :].float()
    device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
    with torch.autocast(device_type=device_type, enabled=False):
        freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)
        freqs_t = freqs[0]
        for dim, offset in enumerate((1, 2), start=1):
            length = module.mrope_section[dim] * 3
            freqs_t[..., slice(offset, length, 3)] = freqs[dim, ..., slice(offset, length, 3)]
        emb = torch.cat((freqs_t, freqs_t), dim=-1)
        cos = emb.cos() * module.attention_scaling
        sin = emb.sin() * module.attention_scaling
    return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def _restore_rope_inv_freq(module):
    """Recompute non-persistent rotary frequencies on CPU in float32.

    The diffusion worker can construct the Qwen backbone while NPU is the
    default device. Its ``theta ** tensor`` reduction differs by about one
    float32 ULP from the CPU reference used by the published checkpoint. The
    frequencies are not stored in safetensors, so recompute and copy them back
    instead of inheriting the device where the module happened to be built.
    """
    compute_name = {
        "default": "compute_default_rope_parameters",
        "axial": "compute_axial_rope_parameters",
    }.get(getattr(module, "rope_type", None))
    if compute_name is None or not hasattr(module, "inv_freq") or not hasattr(module, "config"):
        return
    with torch.device("cpu"), torch.no_grad():
        inv_freq, attention_scaling = getattr(module, compute_name)(module.config)
    module.inv_freq.copy_(inv_freq.to(device=module.inv_freq.device, dtype=module.inv_freq.dtype))
    module.original_inv_freq.copy_(module.inv_freq)
    module.attention_scaling = attention_scaling


def restore_qwen3_vl_reference_numeric_order(qwen):
    """Restore the Qwen3-VL arithmetic used by the pinned Spirit reference.

    Transformers 5 vectorized vision position resampling and changed the order
    of vision and text rotary embeddings. Spirit's published weights were
    evaluated with transformers 4.57, and those changes accumulate through the
    36-layer backbone into a visible action drift on Ascend. Rebind only the two
    affected modules on the policy-owned Qwen instance.
    """
    vision = qwen.model.visual
    text_rotary = qwen.model.language_model.rotary_emb
    vision_rotary = getattr(vision, "rotary_pos_emb", None)
    if vision_rotary is not None:
        _restore_rope_inv_freq(vision_rotary)
    _restore_rope_inv_freq(text_rotary)
    vision.forward = MethodType(_legacy_vision_forward, vision)
    text_rotary.forward = MethodType(_legacy_text_rotary_forward, text_rotary)
