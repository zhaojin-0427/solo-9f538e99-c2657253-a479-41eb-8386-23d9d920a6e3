"""Core quotation algorithm.

A piece of music is described by at most ``MAX_SEGMENTS`` (18) segments,
each identified by a 1-based segment number and a [start_ms, end_ms) range.
A segment can only be muted as a whole. Overlapping segments count only once
toward the licensed duration. The director additionally marks must-listen
periods, which must remain continuously audible, i.e. every elementary time
slice inside a must-listen period has to be covered by at least one kept
segment.

Because n <= 18, every subset of segments (muted / kept) can be enumerated.
Coordinate compression turns all interval endpoints into elementary slices;
each segment and each must-listen period becomes a bitmask over those slices.
The whole search is then integer bit operations over at most 2^18 = 262144
subsets.
"""
from __future__ import annotations

from dataclasses import dataclass

from .models import QuotationResponse, QuotationRow


@dataclass(frozen=True)
class Segment:
    seg_index: int
    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class MustListen:
    start_ms: int
    end_ms: int


def _build_slice_masks(
    segments: list[Segment], must_listens: list[MustListen]
) -> tuple[list[tuple[int, int]], list[int], int]:
    """Compress all endpoints into elementary [coords[i], coords[i+1]) slices.

    Returns ``(slices, segment_masks, required_mask)`` where ``segment_masks``
    is aligned with ``segments`` and ``required_mask`` marks every slice that
    belongs to any must-listen period.
    """
    coords_set: set[int] = set()
    for seg in segments:
        coords_set.add(seg.start_ms)
        coords_set.add(seg.end_ms)
    for ml in must_listens:
        coords_set.add(ml.start_ms)
        coords_set.add(ml.end_ms)
    coords = sorted(coords_set)

    slices = [(coords[i], coords[i + 1]) for i in range(len(coords) - 1)]

    def mask_for(start: int, end: int) -> int:
        mask = 0
        for bit, (lo, hi) in enumerate(slices):
            if start <= lo and hi <= end:
                mask |= 1 << bit
        return mask

    segment_masks = [mask_for(s.start_ms, s.end_ms) for s in segments]
    required_mask = 0
    for ml in must_listens:
        required_mask |= mask_for(ml.start_ms, ml.end_ms)
    return slices, segment_masks, required_mask


def _mask_duration(mask: int, slices: list[tuple[int, int]]) -> int:
    """Total milliseconds covered by the elementary slices in ``mask``."""
    total = 0
    bit = 0
    while mask:
        if mask & 1:
            total += slices[bit][1] - slices[bit][0]
        mask >>= 1
        bit += 1
    return total


def compute_quotation(
    segments: list[Segment], must_listens: list[MustListen]
) -> QuotationResponse:
    """Compute every tier k = 0..n of muted segment counts.

    For each tier return the shortest achievable licensed duration and one
    set of muted segment numbers reaching it; tiers without any feasible
    muted set are reported as infeasible.
    """
    n = len(segments)
    slices, seg_masks, required_mask = _build_slice_masks(segments, must_listens)

    # Incremental DP over subsets. For each segment-subset mask we keep the
    # union of its elementary slices and the union duration in milliseconds.
    size = 1 << n
    union = [0] * size
    duration = [0] * size
    for mask in range(1, size):
        low = mask & -mask  # lowest set bit
        i = low.bit_length() - 1
        prev = mask ^ low
        added_slices = seg_masks[i] & ~union[prev]
        union[mask] = union[prev] | seg_masks[i]
        duration[mask] = duration[prev] + _mask_duration(added_slices, slices)

    baseline = duration[size - 1] if n else 0
    must_listen_ms = _mask_duration(required_mask, slices)

    # Best result per muted-count tier: (duration, muted tuple, kept-mask).
    best: dict[int, tuple[int, tuple[int, ...], int]] = {}
    globally_feasible = False

    for muted_mask in range(size):
        kept_mask = (size - 1) ^ muted_mask
        # Every required slice must be covered by a kept segment, otherwise
        # some must-listen period contains an inaudible (non-music) gap.
        if required_mask & ~union[kept_mask]:
            continue
        globally_feasible = True
        k = muted_mask.bit_count()
        muted_tuple = tuple(
            segments[b].seg_index for b in range(n) if muted_mask & (1 << b)
        )
        d = duration[kept_mask]
        current = best.get(k)
        # Shortest duration wins; ties broken by the lexicographically
        # smallest sorted segment-number list for deterministic output.
        if current is None or (d, muted_tuple) < (current[0], current[1]):
            best[k] = (d, muted_tuple, kept_mask)

    rows: list[QuotationRow] = []
    for k in range(n + 1):
        winner = best.get(k)
        if winner is None:
            rows.append(QuotationRow(muted_count=k, feasible=False))
            continue
        d, muted_tuple, kept_mask = winner
        kept_tuple = tuple(
            segments[b].seg_index for b in range(n) if kept_mask & (1 << b)
        )
        rows.append(
            QuotationRow(
                muted_count=k,
                feasible=True,
                min_licensed_ms=d,
                saved_ms=baseline - d,
                muted_segments=list(muted_tuple),
                kept_segments=list(kept_tuple),
            )
        )

    return QuotationResponse(
        segment_count=n,
        must_listen_count=len(must_listens),
        must_listen_ms=must_listen_ms,
        baseline_licensed_ms=baseline,
        globally_feasible=globally_feasible,
        snapshot_stable=True,
        rows=rows,
    )
