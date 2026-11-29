import pytest
import torch

pytest.importorskip("vllm")

from vllm.vllm_flash_attn import flash_attn_varlen_func

from denoisers.canvas.speculate import MAX_LEVELS, describe, encode, wiring
from denoisers.runtime.attention import tree_mask

BLOCK, PAGE, HEADS, KV_HEADS, DIM, SPAN = 4, 16, 8, 2, 128, 16


def allowed(code: int, ctx: int, length: int) -> torch.Tensor:
    query = torch.arange(length)[:, None]
    key = torch.arange(ctx + length)[None, :]
    low = (ctx + query) - (ctx + query) % BLOCK
    if code < 1:
        return (key < low + BLOCK) | (code < 0)
    cells = length // BLOCK
    fill = describe(torch.tensor([code]), cells, MAX_LEVELS)[2][0].tolist()
    order = [c for c in range(cells) if fill[c]] + [c for c in range(cells) if not fill[c]]
    seen = torch.zeros(cells, cells, dtype=torch.bool)
    for cell in range(cells):
        for other in range(cell + 1):
            seen[cell, order.index(other)] = other == cell or fill[other]
    slot = ((key - ctx) // BLOCK).clamp(0, cells - 1)
    return (key < ctx) | seen[query // BLOCK, slot]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_tree_mask_matches_masked_dense_attention():
    gen = torch.Generator().manual_seed(0)
    codes = [
        encode(1, [1, 0]),
        encode(2, [0, 1, 2]),
        encode(3, [1, 0, 0, 1]),
        encode(0, [2]),
        encode(2, [0, 1, 0], True),
        0,
        0,
        -1,
    ]
    lengths = [n * BLOCK for n in (4, 8, 9, 3, 5, 2, 20, 20)]
    code = torch.tensor(codes)
    count = (torch.tensor(lengths) // BLOCK).clamp(max=SPAN) - 1
    bits = wiring(code, describe(code, SPAN, MAX_LEVELS))[1][torch.arange(len(codes)), count]
    ctxs = [BLOCK * int(n) for n in torch.randint(1, 6, (len(codes),), generator=gen)]
    ctxs[-2] += 1
    seqs = [ctx + length for ctx, length in zip(ctxs, lengths)]
    pages = [-(-seq // PAGE) for seq in seqs]
    order = torch.randperm(sum(pages), generator=gen)
    table = torch.zeros(len(seqs), max(pages), dtype=torch.int32)
    for row, count in enumerate(pages):
        table[row, :count] = order[sum(pages[:row]) : sum(pages[: row + 1])]
    table = table.cuda()
    k = torch.randn(sum(pages), PAGE, KV_HEADS, DIM, generator=gen).bfloat16().cuda()
    v = torch.randn(sum(pages), PAGE, KV_HEADS, DIM, generator=gen).bfloat16().cuda()
    q = torch.randn(sum(lengths), HEADS, DIM, generator=gen).bfloat16().cuda()
    starts = [0, *torch.tensor(lengths).cumsum(0).tolist()]
    out = torch.empty_like(q)
    flash_attn_varlen_func(
        q=q,
        k=k,
        v=v,
        out=out,
        max_seqlen_q=max(lengths),
        cu_seqlens_q=torch.tensor(starts, dtype=torch.int32, device="cuda"),
        max_seqlen_k=max(seqs),
        seqused_k=torch.tensor(seqs, dtype=torch.int32, device="cuda"),
        softmax_scale=DIM**-0.5,
        causal=False,
        block_table=table,
        fa_version=4,
        mask_mod=tree_mask(BLOCK, SPAN),
        aux_tensors=[
            torch.tensor(codes, dtype=torch.int32, device="cuda"),
            bits.cuda().view(-1),
        ],
    )
    for row, (code, ctx, length) in enumerate(zip(codes, ctxs, lengths)):
        keys = torch.arange(ctx + length, device="cuda")
        slots = table[row, keys // PAGE].long()
        key = k[slots, keys % PAGE].float().repeat_interleave(HEADS // KV_HEADS, 1)
        value = v[slots, keys % PAGE].float().repeat_interleave(HEADS // KV_HEADS, 1)
        rows = slice(starts[row], starts[row + 1])
        scores = torch.einsum("qhd,khd->hqk", q[rows].float(), key) * DIM**-0.5
        scores = scores.masked_fill(~allowed(code, ctx, length).cuda(), float("-inf"))
        want = torch.einsum("hqk,khd->qhd", scores.softmax(-1), value)
        torch.testing.assert_close(out[rows].float(), want, atol=1e-2, rtol=0)
