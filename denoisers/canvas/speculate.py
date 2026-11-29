import functools
import heapq

import numpy as np
import torch

from denoisers.canvas.state import CanvasState
from denoisers.canvas.transition import final_prefix
from denoisers.scheduler.widths import CONFIDENCE

MAX_LEVELS, MAX_CHAIN, CLOSED = 3, 15, 1 << 18


def encode(depth: int, chains: list[int], closed: bool = False) -> int:
    return depth + 4 * sum(k * 16**level for level, k in enumerate(chains)) + CLOSED * closed


def lengths(code: torch.Tensor, levels: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    code = code.long()
    tree = code > 0
    depth = torch.where(tree, code % 4, 0)
    powers = 16 ** torch.arange(levels + 1, device=code.device)
    chains = torch.where(tree.unsqueeze(1), (code // 4).unsqueeze(1) // powers % 16, 0)
    spans = (
        torch.arange(levels, device=code.device) * 2
        + 1
        - (tree & (code >= CLOSED)).long().unsqueeze(1)
    )
    return depth, chains, spans + chains.cumsum(1)[:, :levels]


def describe(code: torch.Tensor, cells: int, levels: int) -> tuple[torch.Tensor, ...]:
    depth, chains, fills = lengths(code, levels)
    cell = torch.arange(cells, device=code.device)
    present = torch.arange(levels, device=code.device) < depth.unsqueeze(1)
    at = torch.where(present, fills, cells)
    fill = (cell.view(1, 1, -1) == at.unsqueeze(2)).any(1)
    off = (at.unsqueeze(2) < cell.view(1, 1, -1)).sum(1)
    origin = at.gather(1, (off - 1).clamp(min=0))
    rank = torch.where(off > 0, cell - origin - 1, cell)
    end = torch.where(
        depth > 0, fills.gather(1, (depth - 1).clamp(min=0).unsqueeze(1)).squeeze(1), 0
    )
    end = torch.where(
        depth > 0, end + 1 + chains.gather(1, depth.unsqueeze(1)).squeeze(1) + 1, 1 + chains[:, 0]
    )
    tree = (code > 0).unsqueeze(1)
    node = torch.where(tree, ~fill & (cell < end.unsqueeze(1)), cell < 2)
    return torch.where(tree, off, cell), torch.where(tree, rank, 0), fill & tree, node


def sources(code: torch.Tensor, layout: tuple, levels: int, chains: int) -> torch.Tensor:
    off, rank, fill, node = layout
    cells = off.shape[1]
    index = torch.where(rank > 0, 1 + rank, 0)
    index = torch.where(off > 0, 2 + chains + levels + off - 1, index)
    index = torch.where(
        (off > 0) & (rank > 0), 2 + chains + 2 * levels + (off - 1) * chains + rank - 1, index
    )
    index = torch.where(fill, 2 + chains + off, index)
    index = torch.where(node | fill, index, 1)
    plain = torch.where(torch.arange(cells, device=code.device) == 0, 0, 1)
    return torch.where((code > 0).unsqueeze(1), index, plain)


def wiring(code: torch.Tensor, layout: tuple) -> tuple[torch.Tensor, torch.Tensor]:
    off, _, fill, _ = layout
    cell = torch.arange(off.shape[1], device=code.device)
    tree = (code > 0).view(-1, 1, 1)
    place = torch.where(
        fill.unsqueeze(1),
        off.unsqueeze(1),
        fill.long().cumsum(1).unsqueeze(2) + cell - off.unsqueeze(1),
    )
    place = torch.where(tree, place, cell)
    bits = torch.where(tree, (1 << place) | ((1 << off.unsqueeze(1)) - 1), (2 << cell) - 1)
    return place, bits.int()


def bound(hits: np.ndarray, tries: np.ndarray, confidence: float = CONFIDENCE) -> np.ndarray:
    seen = np.maximum(tries, 1e-9)
    return np.where(tries > 0, np.minimum(1.0, hits / seen + np.sqrt(confidence / (2 * seen))), 1.0)


def rates(stats: np.ndarray, confidence: float = CONFIDENCE) -> tuple[np.ndarray, np.ndarray]:
    chains = (stats.shape[1] - 2) // 2
    useful = bound(stats[1:, -2] - stats[1:, -1], stats[1:, -2], confidence)
    values = bound(stats[:, chains : 2 * chains], stats[:, :chains], confidence).cumprod(1)
    values[1:] *= useful[:, None]
    return values, useful


def allocate(
    width: int,
    values: np.ndarray,
    useful: np.ndarray,
    open_: bool,
    worth: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[int, list[float]]:
    levels, chains = len(useful), values.shape[1]
    values, useful = values.tolist(), useful.tolist()
    worth_values, worth_useful = [part.tolist() for part in worth] if worth else (None, None)
    taken, depth, used, heap, gain = [0] * (levels + 1), 0, 1, [], [1.0]

    def offer(level: int) -> None:
        if taken[level] < chains and (level or open_):
            heapq.heappush(heap, (-values[level][taken[level]], 0, level))

    offer(0)
    heapq.heappush(heap, (-np.inf, 1, 0))
    while heap:
        _, group, level = heapq.heappop(heap)
        cost = 1 + group - (group and not open_ and not depth and width > 2)
        if used + cost > width:
            continue
        if worth:
            if cost > 1:
                fill = min((item for item in heap if not item[1]), default=None)
                gain.append(gain[-1] + (worth_values[fill[2]][taken[fill[2]]] if fill else 0.0))
            gain.append(
                gain[used - 1]
                + (worth_useful[level] if group else worth_values[level][taken[level]])
            )
        used += cost
        if group:
            depth += 1
            if depth < levels:
                heapq.heappush(heap, (-useful[depth] / 2, 1, depth))
        else:
            taken[level] += 1
        offer(depth if group else level)
    code = encode(depth, taken, depth > 0 and not open_) if depth or taken[0] else 0
    return code, gain + gain[-1:] * (width - len(gain))


def shapes(stats: np.ndarray, width: int) -> tuple[int, int]:
    values, useful = rates(stats)
    return allocate(width, values, useful, True)[0], allocate(width, values, useful, False)[0]


def gains(stats: np.ndarray, width: int) -> list[float]:
    return allocate(width, *rates(stats), True, rates(stats, 0.0))[1]


@functools.cache
def nodes(code: int, cells: int, levels: int) -> np.ndarray:
    return describe(torch.tensor([code]), cells, levels)[3][0].numpy()


def settle(
    state: CanvasState,
    slots: torch.Tensor,
    packed: torch.Tensor,
    scores: torch.Tensor,
    tokens: torch.Tensor,
    policy,
    seed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    block, mask_id = state.block_length, state.mask_id
    levels, chains = state.ahead.shape[1], state.guess.shape[2]
    cells, offsets = scores.shape[2], scores.shape[0]
    count, opened, shut = packed[0], packed[1], packed[2]
    rows = torch.arange(len(slots), device=count.device)
    code = state.mode[slots].long()
    canvas, steps = state.canvas[slots], state.step[slots]
    shift, width, closing = state.shift[slots], state.width[slots], state.committing[slots]
    guess, fed = state.guess[slots], state.fill[slots]
    ahead, ahead_steps = state.ahead[slots], state.ahead_step[slots]
    ahead_done, stops = state.ahead_done[slots], state.stops[slots]
    cells_of = torch.arange(block, device=canvas.device)
    blank = torch.full_like(canvas, mask_id)
    start = (
        blank
        if seed is None
        else blank.scatter(1, cells_of[:1].expand(len(seed), 1), seed.unsqueeze(1))
    )
    zero, full = torch.zeros_like(shift), torch.full_like(width, block)
    depth, chain, fill_at = lengths(code, levels)
    tree = code > 0

    def out(cell):
        at = cell.clamp(max=cells - 1)
        return scores[:, rows, at], tokens[:, rows, at]

    def take(hit, new, old):
        flag = hit.view(1, -1, 1)
        return torch.where(flag, new[0], old[0]), torch.where(flag, new[1], old[1])

    def move(canvas, steps, shift, width, preds):
        after, done = policy.move(canvas, steps, shift, width, preds[1][0], preds[0][0])
        return after, done | final_prefix(after, shift, stops, mask_id)

    cap = block * levels

    def emit(flag, sampled, num_sampled):
        packed = canvas.gather(1, (cells_of + shift.unsqueeze(1)).clamp(max=block - 1))
        kept = torch.where(flag, (width - shift).clamp(min=0), 0)
        spot = torch.where(cells_of < kept.unsqueeze(1), num_sampled.unsqueeze(1) + cells_of, cap)
        return sampled.scatter(1, spot, packed), num_sampled + kept

    def follow(base, base_steps, base_shift, base_width, preds):
        made = []
        for k in range(chains):
            pick = min(k + 1, offsets - 1)
            base = policy.move(
                base, base_steps + k, base_shift, base_width, preds[1][pick], preds[0][pick]
            )[0]
            made.append(base)
        return torch.stack(made, 1)

    tries = torch.zeros(len(slots), levels + 1, chains, dtype=torch.bool, device=count.device)
    hits = torch.zeros_like(tries)
    alive = count >= 1
    committing = closing
    wide = (depth > 0) & (fill_at[:, 0] < count)
    early = wide & closing & (canvas == fed[:, 0]).all(1)
    fresh, moved = alive & closing & ~early, alive & ~closing
    sampled, num_sampled = emit(fresh, canvas.new_zeros(len(slots), cap + 1), zero)
    preds = out(torch.zeros_like(count))
    after, done = move(canvas, steps, shift, width, preds)
    canvas = torch.where(fresh.unsqueeze(1), start, torch.where(moved.unsqueeze(1), after, canvas))
    steps = torch.where(fresh, 0, torch.where(moved, steps + 1, steps))
    shift = torch.where(fresh, 0, shift)
    width = torch.where(fresh, block, width)
    closing = torch.where(moved, done, closing & ~fresh)
    advance = (fresh | moved).int()

    ok = alive & ~committing
    for k in range(1, chains + 1):
        cell = torch.full_like(count, k)
        node = (chain[:, 0] >= k) & (cell < count) & ~committing
        hit = node & ok & (canvas == guess[:, 0, k - 1]).all(1) & ~closing
        found = out(cell)
        after, done = move(canvas, steps, shift, width, found)
        canvas = torch.where(hit.unsqueeze(1), after, canvas)
        steps, advance = steps + hit, advance + hit
        closing = torch.where(hit, done, closing)
        preds = take(hit, found, preds)
        tries[:, 0, k - 1], hits[:, 0, k - 1] = node & ok, hit
        ok = hit

    one = torch.ones_like(count)
    hit = ~tree & committing & (one < count)
    if seed is not None:
        hit = hit & (canvas == guess[:, 0, 0]).all(1)
    found = out(one)
    after, done = move(canvas, steps, shift, width, found)
    canvas = torch.where(hit.unsqueeze(1), after, canvas)
    steps, advance = steps + hit, advance + hit
    closing = torch.where(hit, done, closing)
    preds = take(hit, found, preds)

    upcoming = preds[1][min(1, offsets - 1)]
    fills = [torch.where((canvas == mask_id) & ~closing.unsqueeze(1), upcoming, canvas)]
    future = []
    grown = torch.zeros(len(slots), levels, dtype=ahead_steps.dtype, device=count.device)
    for level in range(levels):
        main = fill_at[:, level] + 1
        growing = (depth > level) & (main < count) & ~ahead_done[:, level]
        lead = out(main)
        base, base_steps, base_done = ahead[:, level], ahead_steps[:, level], ahead_done[:, level]
        after, done = move(base, base_steps, zero, full, lead)
        base = torch.where(growing.unsqueeze(1), after, base)
        base_steps, base_done = base_steps + growing, torch.where(growing, done, base_done)
        ok = growing
        for k in range(1, chains + 1):
            cell = main + k
            node = (depth > level) & (chain[:, level + 1] >= k) & (cell < count) & growing
            hit = node & ok & (base == guess[:, level + 1, k - 1]).all(1) & ~base_done
            found = out(cell)
            after, done = move(base, base_steps, zero, full, found)
            base = torch.where(hit.unsqueeze(1), after, base)
            base_steps, base_done = base_steps + hit, torch.where(hit, done, base_done)
            lead = take(hit, found, lead)
            tries[:, level + 1, k - 1], hits[:, level + 1, k - 1] = node & ok, hit
            ok = hit
        grown[:, level] = base_steps - ahead_steps[:, level]
        ahead[:, level], ahead_steps[:, level], ahead_done[:, level] = base, base_steps, base_done
        future.append(lead)
        later = fed[:, level + 1] if level + 1 < levels else base
        guessed = torch.where(base == mask_id, lead[1][0], base)
        fills.append(torch.where(growing.unsqueeze(1), guessed, later))
    fills = torch.stack(fills, 1)
    same = (fills[:, :levels] == fed).all(2)
    valid = wide.unsqueeze(1) & same.cumprod(1).bool()
    plain = (shift == 0) & (width == block)
    landing = [closing & valid[:, 0] & (committing | plain)]
    for level in range(1, levels):
        present = (depth > level) & (fill_at[:, level] < count) & ahead_done[:, level - 1]
        landing.append(landing[-1] & plain & present & valid[:, level])
    landed = torch.stack(landing, 1).sum(1)

    def pull(values, empty, flag, dim=1):
        moved = torch.cat(
            [
                values.narrow(dim, 1, values.shape[dim] - 1),
                torch.full_like(values.narrow(dim, 0, 1), empty),
            ],
            dim,
        )
        shape = [1] * values.dim()
        shape[dim - 1] = -1
        return torch.where(flag.view(shape), moved, values)

    future = (
        torch.stack([lead[0] for lead in future], 2),
        torch.stack([lead[1] for lead in future], 2),
    )
    for level in range(levels):
        flag = landed > level
        sampled, num_sampled = emit(flag, sampled, num_sampled)
        advance = advance + torch.where(flag, ahead_steps[:, 0] + 1, 0)
        canvas = torch.where(flag.unsqueeze(1), ahead[:, 0], canvas)
        steps = torch.where(flag, ahead_steps[:, 0], steps)
        closing = torch.where(flag, ahead_done[:, 0], closing)
        shift = torch.where(flag, 0, shift)
        width = torch.where(flag, block, width)
        preds = take(flag, (future[0][:, :, 0], future[1][:, :, 0]), preds)
        ahead, ahead_steps = pull(ahead, mask_id, flag), pull(ahead_steps, 0, flag)
        ahead_done, valid = pull(ahead_done, False, flag), pull(valid, False, flag)
        fills = pull(fills, mask_id, flag)
        future = pull(future[0], 0.0, flag, 2), pull(future[1], mask_id, flag, 2)
    fills = fills[:, :levels]

    masked = (canvas == mask_id) & ~closing.unsqueeze(1)
    target = torch.where(masked.any(1), opened, shut)
    lost = torch.where(valid, 0, ahead_steps)
    ahead = torch.where(valid.unsqueeze(2), ahead, blank.unsqueeze(1))
    ahead_steps = torch.where(valid, ahead_steps, 0)
    ahead_done = valid & ahead_done

    made = follow(canvas, steps, shift, width, preds)
    made = torch.where(
        closing.view(-1, 1, 1), (canvas if seed is None else start).unsqueeze(1), made
    )
    branches = [made]
    for level in range(levels):
        lead = (future[0][:, :, level], future[1][:, :, level])
        branches.append(follow(ahead[:, level], ahead_steps[:, level], zero, full, lead))
    guess = torch.stack(branches, 1)

    state.canvas[slots], state.step[slots], state.committing[slots] = canvas, steps, closing
    state.shift[slots], state.width[slots] = shift, width
    state.salt[slots] += fresh.long() + landed
    state.fill[slots], state.guess[slots] = fills, guess
    state.mode[slots] = target.to(state.mode.dtype)
    state.ahead[slots], state.ahead_step[slots], state.ahead_done[slots] = (
        ahead,
        ahead_steps,
        ahead_done,
    )
    parts = torch.cat(
        [canvas.unsqueeze(1), start.unsqueeze(1), made, fills, ahead, guess[:, 1:].flatten(1, 2)], 1
    )
    layout = describe(target, cells, levels)
    index = sources(target, layout, levels, chains)
    cell = torch.arange(cells, device=count.device)
    place, state.bits[slots, :, :cells] = wiring(target, layout)
    state.back[slots] = (cell - layout[0]) * block
    state.place[slots] = (place - cell) * block
    drafts = parts.gather(1, index.unsqueeze(2).expand(-1, -1, block)).flatten(1)
    growth = torch.stack([grown.float(), lost.float()], 2)
    growth = torch.cat([growth.new_zeros(len(slots), 1, 2), growth], 1)
    stats = torch.cat([tries.float(), hits.float(), growth], 2)
    return sampled[:, :cap], num_sampled, drafts, advance, stats
