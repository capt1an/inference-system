import torch
from torch import nn
import triton
import triton.language as tl
import torch.nn.functional as F

# from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache

from inference_system.utils.context import get_context

@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    idx = tl.program_id(0)
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    slot = tl.load(slot_mapping_ptr + idx)
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    # print("k_cache.shape:", k_cache.shape, "stride:", k_cache.stride())
    # print("v_cache.shape:", v_cache.shape, "stride:", v_cache.stride())
    # print("key.shape:", key.shape, "stride:", key.stride())

    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)


class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads # 12
        self.head_dim = head_dim # 每个 head 的维度 = hidden_size / num_heads = 1536 / 12 = 128。
        self.scale = scale # softmax 缩放系数
        self.num_kv_heads = num_kv_heads # KV head 数量 = 2。
        self.k_cache = self.v_cache = torch.tensor([]) # 存放历史的 KV cache

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        o: torch.Tensor
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache

        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
        if context.is_prefill:
            if context.block_tables is not None:    # prefix cache
                k, v = k_cache, v_cache
            
            print("q.shape:", q.shape)
            print("k.shape:", k.shape)
            print("v.shape:", v.shape)
            o = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                is_causal=True,
                scale=self.scale
            )
        else:    # decode            
            print("q.shape:", q.shape)
            print("k_cache.shape:", k_cache.shape)
            print("v_cache.shape:", v_cache.shape)
            o = F.scaled_dot_product_attention(
                q, k_cache, v_cache,
                attn_mask=None,
                is_causal=True,
                scale=self.scale
            )

        o = o.view(-1, self.num_heads * self.head_dim)
        return o
