# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import torch

try:
    import flash_attn_interface
    FLASH_ATTN_3_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_3_AVAILABLE = False

try:
    import flash_attn
    FLASH_ATTN_2_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_2_AVAILABLE = False

import warnings

__all__ = [
    'flash_attention',
    'attention',
]


def _sdpa_attention(
    q,
    k,
    v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    window_size=(-1, -1),
    dtype=torch.bfloat16,
):
    half_dtypes = (torch.float16, torch.bfloat16)
    assert dtype in half_dtypes

    b, lq, lk = q.size(0), q.size(1), k.size(1)
    out_dtype = q.dtype
    has_q_lens = q_lens is not None
    has_k_lens = k_lens is not None

    def half(x):
        return x if x.dtype in half_dtypes else x.to(dtype)

    q = half(q)
    k = half(k)
    v = half(v)
    q = q.to(v.dtype)
    k = k.to(v.dtype)

    if q_lens is not None:
        q_lens = torch.as_tensor(q_lens, dtype=torch.long, device=q.device)
    else:
        q_lens = torch.full((b,), lq, dtype=torch.long, device=q.device)
    if k_lens is not None:
        k_lens = torch.as_tensor(k_lens, dtype=torch.long, device=q.device)
    else:
        k_lens = torch.full((b,), lk, dtype=torch.long, device=q.device)

    if q_scale is not None:
        q = q * q_scale

    q = q.transpose(1, 2).to(dtype)
    k = k.transpose(1, 2).to(dtype)
    v = v.transpose(1, 2).to(dtype)
    if q.size(1) != k.size(1):
        assert q.size(1) % k.size(1) == 0
        repeat = q.size(1) // k.size(1)
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)

    kwargs = {}
    if softmax_scale is not None:
        kwargs['scale'] = softmax_scale

    needs_window_mask = window_size != (-1, -1)
    needs_causal_mask = causal
    needs_length_loop = has_q_lens or has_k_lens
    if not needs_window_mask and not needs_causal_mask and not needs_length_loop:
        out = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            is_causal=False,
            dropout_p=dropout_p,
            **kwargs,
        )
    else:
        out = torch.zeros(
            (b, q.size(1), lq, v.size(-1)), dtype=v.dtype, device=v.device)
        left, right = window_size
        for i in range(b):
            q_len_i = int(q_lens[i].item())
            k_len_i = int(k_lens[i].item())
            if q_len_i == 0 or k_len_i == 0:
                continue

            qi = q[i:i + 1, :, :q_len_i, :]
            ki = k[i:i + 1, :, :k_len_i, :]
            vi = v[i:i + 1, :, :k_len_i, :]

            attn_mask = None
            valid_rows = None
            if needs_causal_mask or needs_window_mask:
                q_idx = torch.arange(q_len_i, device=q.device).view(q_len_i, 1)
                k_idx = torch.arange(k_len_i, device=q.device).view(1, k_len_i)
                center = q_idx + k_len_i - q_len_i
                attn_mask = torch.ones(
                    (q_len_i, k_len_i), dtype=torch.bool, device=q.device)
                if needs_causal_mask:
                    attn_mask = attn_mask & (k_idx <= center)
                if needs_window_mask:
                    if left != -1:
                        attn_mask = attn_mask & (k_idx >= center - left)
                    if right != -1:
                        attn_mask = attn_mask & (k_idx <= center + right)
                valid_rows = attn_mask.any(dim=-1)

            out_i = torch.nn.functional.scaled_dot_product_attention(
                qi,
                ki,
                vi,
                attn_mask=attn_mask,
                is_causal=False,
                dropout_p=dropout_p,
                **kwargs,
            )
            if valid_rows is not None:
                out_i = out_i.masked_fill(~valid_rows.view(1, 1, q_len_i, 1), 0)
            out[i:i + 1, :, :q_len_i, :] = out_i

    out = out.transpose(1, 2).contiguous()
    return out.type(out_dtype)


def flash_attention(
    q,
    k,
    v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
    dtype=torch.bfloat16,
    version=None,
):
    """
    q:              [B, Lq, Nq, C1].
    k:              [B, Lk, Nk, C1].
    v:              [B, Lk, Nk, C2]. Nq must be divisible by Nk.
    q_lens:         [B].
    k_lens:         [B].
    dropout_p:      float. Dropout probability.
    softmax_scale:  float. The scaling of QK^T before applying softmax.
    causal:         bool. Whether to apply causal attention mask.
    window_size:    (left right). If not (-1, -1), apply sliding window local attention.
    deterministic:  bool. If True, slightly slower and uses more memory.
    dtype:          torch.dtype. Apply when dtype of q/k/v is not float16/bfloat16.
    """
    half_dtypes = (torch.float16, torch.bfloat16)
    assert dtype in half_dtypes

    if q.device.type != 'cuda' or not (FLASH_ATTN_2_AVAILABLE
                                       or FLASH_ATTN_3_AVAILABLE):
        return _sdpa_attention(
            q=q,
            k=k,
            v=v,
            q_lens=q_lens,
            k_lens=k_lens,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            q_scale=q_scale,
            causal=causal,
            window_size=window_size,
            dtype=dtype,
        )

    assert q.size(-1) <= 256

    # params
    b, lq, lk, out_dtype = q.size(0), q.size(1), k.size(1), q.dtype

    def half(x):
        return x if x.dtype in half_dtypes else x.to(dtype)

    # preprocess query
    if q_lens is None:
        q = half(q.flatten(0, 1))
        q_lens = torch.tensor(
            [lq] * b, dtype=torch.int32).to(
                device=q.device, non_blocking=True)
    else:
        q = half(torch.cat([u[:v] for u, v in zip(q, q_lens)]))

    # preprocess key, value
    if k_lens is None:
        k = half(k.flatten(0, 1))
        v = half(v.flatten(0, 1))
        k_lens = torch.tensor(
            [lk] * b, dtype=torch.int32).to(
                device=k.device, non_blocking=True)
    else:
        k = half(torch.cat([u[:v] for u, v in zip(k, k_lens)]))
        v = half(torch.cat([u[:v] for u, v in zip(v, k_lens)]))

    q = q.to(v.dtype)
    k = k.to(v.dtype)

    if q_scale is not None:
        q = q * q_scale

    if version is not None and version == 3 and not FLASH_ATTN_3_AVAILABLE:
        warnings.warn(
            'Flash attention 3 is not available, use flash attention 2 instead.'
        )

    # apply attention
    if (version is None or version == 3) and FLASH_ATTN_3_AVAILABLE:
        # Note: dropout_p, window_size are not supported in FA3 now.
        x = flash_attn_interface.flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=torch.cat([q_lens.new_zeros([1]), q_lens]).cumsum(
                0, dtype=torch.int32).to(q.device, non_blocking=True),
            cu_seqlens_k=torch.cat([k_lens.new_zeros([1]), k_lens]).cumsum(
                0, dtype=torch.int32).to(q.device, non_blocking=True),
            seqused_q=None,
            seqused_k=None,
            max_seqlen_q=lq,
            max_seqlen_k=lk,
            softmax_scale=softmax_scale,
            causal=causal,
            deterministic=deterministic)[0].unflatten(0, (b, lq))
    else:
        assert FLASH_ATTN_2_AVAILABLE
        x = flash_attn.flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=torch.cat([q_lens.new_zeros([1]), q_lens]).cumsum(
                0, dtype=torch.int32).to(q.device, non_blocking=True),
            cu_seqlens_k=torch.cat([k_lens.new_zeros([1]), k_lens]).cumsum(
                0, dtype=torch.int32).to(q.device, non_blocking=True),
            max_seqlen_q=lq,
            max_seqlen_k=lk,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            deterministic=deterministic).unflatten(0, (b, lq))

    # output
    return x.type(out_dtype)


def attention(
    q,
    k,
    v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
    dtype=torch.bfloat16,
    fa_version=None,
):
    return flash_attention(
        q=q,
        k=k,
        v=v,
        q_lens=q_lens,
        k_lens=k_lens,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        q_scale=q_scale,
        causal=causal,
        window_size=window_size,
        deterministic=deterministic,
        dtype=dtype,
        version=fa_version,
    )
