import numpy as np
import pytest
import torch

from denoisers.canvas.speculate import MAX_LEVELS, describe, encode, gains, settle, shapes, wiring
from denoisers.canvas.state import CanvasState
from denoisers.policies.decode.dream import Dream
from denoisers.policies.decode.fast_dllm import FastDLLM
from denoisers.policies.decode.llada import LLaDA
from denoisers.policies.decode.low_confidence import LowConfidence

BLOCK = 4
MASK = 9
VOCAB = 6
BLOCKS = 12
THRESHOLD = 0.6


def model(prefix: list[int], cells: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    start = len(prefix)
    logits = torch.empty(BLOCK, VOCAB)
    for i in range(BLOCK):
        seen = sum((j + 1) * t for j, t in enumerate(prefix[-BLOCK:]))
        base = torch.Generator().manual_seed(start + i + 31 * seen)
        noise = torch.Generator().manual_seed(hash((start, i, *cells.tolist())) % (1 << 31))
        logits[i] = 3 * torch.randn(VOCAB, generator=base) + torch.randn(VOCAB, generator=noise)
    return torch.softmax(logits, -1).max(-1)


POLICIES = {
    "low_confidence": LowConfidence(MASK, BLOCK, BLOCK, THRESHOLD),
    "llada": LLaDA(MASK, BLOCK, 2, BLOCK),
    "dream": Dream(MASK, BLOCK, BLOCK),
    "fast_dllm": FastDLLM(MASK, BLOCK, 2, THRESHOLD),
}


def reference(policy, seeded: bool = False) -> tuple[list[int], int]:
    zero, full = torch.zeros(1, dtype=torch.int64), torch.full((1,), BLOCK)
    out, forwards, start = [], 0, torch.full((1, BLOCK), MASK)
    for _ in range(BLOCKS):
        canvas, done, step = start, False, 0
        while not done:
            confidence, tokens = model(out, canvas[0])
            canvas, done = policy.move(
                canvas, torch.tensor([step]), zero, full, tokens[None], confidence[None]
            )
            step += 1
            forwards += 1
        start = torch.full((1, BLOCK), MASK)
        if seeded:
            start[0, 0] = model(out, canvas[0])[1][-1]
        out += canvas[0].tolist()
        forwards += 1
    return out, forwards


def decode(
    widths, policy=None, stop: int | None = None, leave=True, seeded=False
) -> tuple[list[int], int, int]:
    policy = policy or POLICIES["low_confidence"]
    cells = max(widths)
    levels, chains = min(MAX_LEVELS, max(1, (cells - 1) // 2)), max(1, min(cells - 2, BLOCK - 1))
    state = CanvasState(
        1, BLOCK, MASK, torch.device("cpu"), levels=levels, chains=chains, cells=cells
    )
    state.begin(0, torch.empty(0, dtype=torch.int64), 0)
    state.stop_at(0, {stop} if leave else ())
    slots = torch.arange(1)
    drafts = torch.full((cells * BLOCK,), MASK)
    stats = torch.zeros(levels + 1, 2 * chains + 2)
    out, forwards, advanced = [], 0, 0
    while len(out) < BLOCKS * BLOCK and stop not in out:
        count = widths[forwards % len(widths)]
        opened, shut = shapes(stats.numpy(), cells)
        packed = torch.tensor([[count], [opened], [shut]])
        layout = describe(state.mode, cells, levels)
        _, _, fill, node = layout
        place = wiring(state.mode, layout)[0][0, count - 1]
        scores = torch.zeros(1, 1, cells, BLOCK)
        tokens = torch.zeros(1, 1, cells, BLOCK, dtype=torch.int64)
        tree = int(state.mode[0]) > 0
        kv = {}
        for cell in range(count):
            seen = [c for c in range(cell) if fill[0, c]] if tree else range(cell)
            prefix = out + [t for c in seen for t in drafts[c * BLOCK : (c + 1) * BLOCK].tolist()]
            block = drafts[cell * BLOCK : (cell + 1) * BLOCK]
            kv[int(place[cell])] = (prefix, block.tolist())
            if node[0, cell]:
                scores[0, 0, cell], tokens[0, 0, cell] = model(prefix, block)
        seed = model(out, drafts[:BLOCK])[1][-1:] if seeded else None
        sampled, num_sampled, rows, advance, stat = settle(
            state, slots, packed, scores, tokens, policy, seed
        )
        stats += stat.sum(0)
        drafts = rows[0]
        got = sampled[0, : int(num_sampled[0])].tolist()
        for at in range(0, len(got), BLOCK):
            prefix, made = kv[at // BLOCK]
            cut = got.index(stop, at) + 1 - at if stop in got[at : at + BLOCK] else BLOCK
            assert (prefix, made[:cut]) == (out + got[:at], got[at : at + cut])
        out += got
        forwards += 1
        advanced += int(advance[0])
    return out, forwards, advanced - int(state.step[0])


@pytest.mark.parametrize("name", list(POLICIES))
@pytest.mark.parametrize(
    "widths",
    [(1,), (2,), (3,), (4,), (5,), (6,), (7,), (8,), (12,), (4, 1, 3, 12, 2, 5, 2, 7, 3, 6, 4, 1)],
)
def test_speculation_matches_reference_decoder(widths, name):
    expected, plain = reference(POLICIES[name])
    out, _, advanced = decode(widths, POLICIES[name])
    assert out[: len(expected)] == expected
    assert advanced == plain


@pytest.mark.parametrize("name", ["dream", "fast_dllm"])
@pytest.mark.parametrize("widths", [(1,), (2,), (2, 1, 2, 2, 1)])
def test_seed_guess_matches_seeded_reference(widths, name):
    expected, plain = reference(POLICIES[name], seeded=True)
    out, _, advanced = decode(widths, POLICIES[name], seeded=True)
    assert out[: len(expected)] == expected
    assert advanced == plain


def test_finished_aheads_commit_with_the_canvas():
    cells, code = 7, encode(3, [0, 0, 0, 0])
    state = CanvasState(1, BLOCK, MASK, torch.device("cpu"), levels=3, chains=3, cells=cells)
    state.begin(0, torch.empty(0, dtype=torch.int64), 0)
    blocks = torch.tensor([[1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 0], [4, 5, 0, 1]])
    state.canvas[0] = torch.tensor([1, 2, 3, MASK])
    state.step[0], state.mode[0] = 3, code
    state.fill[0], state.ahead[0, :2] = blocks[:3], blocks[1:3]
    state.ahead_step[0, :2], state.ahead_done[0, :2] = BLOCK, True
    tokens = blocks[torch.tensor([0, 0, 1, 1, 2, 2, 3])].view(1, 1, cells, BLOCK)
    packed = torch.tensor([[cells], [code], [encode(3, [0, 0, 0, 0], True)]])
    scores = torch.ones(1, 1, cells, BLOCK)
    sampled, num_sampled, *_ = settle(
        state, torch.arange(1), packed, scores, tokens, POLICIES["low_confidence"]
    )
    assert sampled[0, : int(num_sampled[0])].tolist() == blocks[:3].flatten().tolist()
    assert state.canvas[0].tolist() == blocks[3].tolist()
    layout = describe(torch.tensor([code]), cells, 3)
    assert wiring(torch.tensor([code]), layout)[0][0, cells - 1, [1, 3, 5]].tolist() == [0, 1, 2]


def test_untried_layouts_keep_the_next_block():
    assert shapes(np.zeros((2, 6)), 4) == (encode(1, [1, 0]), encode(1, [0, 2], True))


def test_gains_count_measured_rates_of_the_layout_at_each_width():
    stats = np.zeros((2, 6))
    assert gains(stats, 4) == [1, 2, 2, 3]
    stats[0, :2], stats[0, 2:4] = 100, [50, 0]
    assert gains(stats, 2) == [1, 1.5]


def test_wider_layouts_need_fewer_forwards():
    _, plain = reference(POLICIES["low_confidence"])
    counts = [decode((width,))[1] for width in range(1, 9)]
    assert counts[0] == plain
    assert counts[3] < counts[1] < counts[0]
    assert max(counts[1:]) < counts[0]


@pytest.mark.parametrize("name", list(POLICIES))
def test_final_prefix_exit_keeps_the_text_before_the_stop(name):
    expected, _ = reference(POLICIES[name])
    saved = 0
    for width in (1, 2, 4):
        for stop in set(expected):
            cut = expected.index(stop) + 1
            out, forwards, _ = decode((width,), POLICIES[name], stop)
            _, slow, _ = decode((width,), POLICIES[name], stop, leave=False)
            assert out[:cut] == expected[:cut]
            assert forwards <= slow
            saved += slow - forwards
    assert saved
