"""Run with SGLang's FA3 on one H200. Reproduce one TP2 rank, no weights."""

import torch
from sglang.kernels.ops.attention.flash_attention_v3 import flash_attn_with_kvcache

torch.manual_seed(42)
torch.set_default_device("cuda")
q = torch.randn(24, 16, 128, dtype=torch.bfloat16)
k = torch.randn(4 * 8192, 1, 1, 128, dtype=q.dtype)
v = torch.randn_like(k)
page = torch.arange(4 * 8192, dtype=torch.int32).reshape(4, 8192)
out = torch.empty_like(q)
prefix = torch.tensor([298, 298, 295, 297], dtype=torch.int32)
length = torch.full_like(prefix, 6)
cache = prefix + length


def offsets(x):
    return torch.nn.functional.pad(x.cumsum(0, dtype=torch.int32), (1, 0))


cq, ck = offsets(length), offsets(cache)


def forward(splits):
    return flash_attn_with_kvcache(
        q=q,
        k_cache=k,
        v_cache=v,
        page_table=page,
        cache_seqlens=cache,
        cu_seqlens_q=cq,
        cu_seqlens_k_new=ck,
        max_seqlen_q=8,
        causal=True,
        num_splits=splits,
        out=out,
    )


for splits in (0, 1):
    length.fill_(6)
    cache.copy_(prefix + length)
    cq.copy_(offsets(length))
    ck.copy_(offsets(cache))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            forward(splits)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = forward(splits)
    assert result.data_ptr() == out.data_ptr()
    for last in (9, 8):
        length.copy_(torch.tensor([4, 4, 7, last], dtype=torch.int32))
        cache.copy_(prefix + length)
        cq.copy_(offsets(length))
        ck.copy_(offsets(cache))
        outputs = []
        for value in (19, -23):
            out.fill_(value)
            graph.replay()
            outputs.append(out[:23].clone())
        a, b = outputs
        missed = (a == 19) & (b == -23)
        counts = missed.flatten(1).sum(1).tolist()
        print("splits", splits, "last", last, "live misses", sum(counts), counts[15:])
        assert not any(counts[:15])
        if last == 8:
            assert torch.equal(a, b) and torch.isfinite(a).all()
        elif splits == 0:
            assert sum(counts) > 0, "Original issue did not reproduce on this backend"
