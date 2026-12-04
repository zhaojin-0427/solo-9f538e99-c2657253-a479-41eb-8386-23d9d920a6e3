"""Core quotation algorithm: region decomposition + per-region enumeration.

A piece of music is described by at most ``MAX_SEGMENTS`` (18) segments,
each identified by a 1-based segment number and a [start_ms, end_ms) range.
A segment can only be muted as a whole. Overlapping segments count only once
toward the licensed duration. The director additionally marks must-listen
periods, which must remain continuously audible.

The same piece typically reappears only after several scenes, so its
segments form a few *disjoint soundtrack regions*: overlap-connected
components of segments whose time ranges are pairwise disjoint between
regions. A mute decision inside one region never changes the duration or
feasibility inside another region, so each region is solved independently
with a full subset enumeration (n <= 18) and the per-region tier tables are
then merged once across the whole film. This avoids enumerating cross-region
mute combinations.

Must-listen audibility is global: if any must-listen period crosses a
soundtrack gap (a stretch not covered by any segment, including gaps
between regions), no mute choice can repair it and every tier is infeasible.

Region solutions are cached in a bounded, process-resident cache keyed by
the region geometry and the must-listen periods clipped to that region.
Repeatedly adding/removing an annotation in one place therefore recomputes
only that region; the other regions are served from cache. The cache holds
at most one entry per current region (so at most ``MAX_SEGMENTS`` entries)
and never grows with the number of annotation edits.
"""
from __future__ import annotations

import threading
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


@dataclass(frozen=True)
class Region:
    """One overlap-connected group of segments.

    ``segments`` is ordered by segment number so local output and cache
    keys are deterministic.
    """

    region_id: int
    segments: tuple[Segment, ...]
    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class LocalOption:
    """Best feasible mute choice of one region at one local mute tier."""

    muted_count: int
    duration_ms: int
    muted: tuple[int, ...]
    kept: tuple[int, ...]


@dataclass
class RegionResult:
    """Everything a region contributes to one quotation computation."""

    region: Region
    must_listen_signature: tuple[tuple[int, int], ...]
    # local_tiers[k] is the shortest feasible choice muting exactly k
    # segments, or None when no feasible choice exists at that tier.
    local_tiers: list[LocalOption | None]
    cached: bool = False


# --------------------------------------------------------------------------- #
# Region decomposition
# --------------------------------------------------------------------------- #
def build_regions(segments: list[Segment]) -> list[Region]:
    """Group segments into overlap-connected components.

    Two segments whose half-open ranges merely touch (one ``end_ms`` equals
    the other's ``start_ms``) do not overlap and end up in different
    regions; the shared instant has zero duration anyway.
    """
    ordered = sorted(segments, key=lambda s: (s.start_ms, s.end_ms, s.seg_index))
    regions: list[Region] = []
    current: list[Segment] = []
    current_end: int | None = None

    for seg in ordered:
        if current and seg.start_ms < current_end:  # strict: touching stays separate
            current.append(seg)
            if seg.end_ms > current_end:
                current_end = seg.end_ms
        else:
            if current:
                regions.append(_make_region(len(regions), current))
            current = [seg]
            current_end = seg.end_ms
    if current:
        regions.append(_make_region(len(regions), current))
    return regions


def _make_region(region_id: int, segments: list[Segment]) -> Region:
    by_number = tuple(sorted(segments, key=lambda s: s.seg_index))
    return Region(
        region_id=region_id,
        segments=by_number,
        start_ms=min(s.start_ms for s in by_number),
        end_ms=max(s.end_ms for s in by_number),
    )


# --------------------------------------------------------------------------- #
# Global must-listen feasibility
# --------------------------------------------------------------------------- #
def find_audibility_gap(
    must_listens: list[MustListen], segments: list[Segment]
) -> tuple[int, int] | None:
    """Return a (start, end) stretch of a must-listen period that no segment
    covers, or None when every period stays continuously audible.

    The check works on the union of all segments, so it also detects a
    must-listen period crossing the silence gap between two soundtrack
    regions.
    """
    if not must_listens:
        return None
    covers = sorted((s.start_ms, s.end_ms) for s in segments)
    for ml in sorted(must_listens, key=lambda m: (m.start_ms, m.end_ms)):
        cursor = ml.start_ms
        for lo, hi in covers:
            if hi <= cursor:
                continue  # cover ends at/before the uncovered cursor: useless
            if lo > cursor:
                # The next cover starts after an uncovered stretch.
                return (cursor, min(lo, ml.end_ms))
            # This cover starts no later than cursor and extends past it,
            # so it covers [cursor, hi); advance, but never beyond ml.end.
            cursor = min(hi, ml.end_ms)
            if cursor >= ml.end_ms:
                break
        if cursor < ml.end_ms:
            return (cursor, ml.end_ms)
    return None


def union_duration(intervals: list[MustListen] | list[tuple[int, int]]) -> int:
    """Total milliseconds in the union of half-open [start, end) intervals."""
    if not intervals:
        return 0
    ordered = sorted(
        (iv.start_ms, iv.end_ms) if isinstance(iv, MustListen) else iv
        for iv in intervals
    )
    total = 0
    cur_lo, cur_hi = ordered[0]
    for lo, hi in ordered[1:]:
        if lo <= cur_hi:
            if hi > cur_hi:
                cur_hi = hi
        else:
            total += cur_hi - cur_lo
            cur_lo, cur_hi = lo, hi
    total += cur_hi - cur_lo
    return total


# --------------------------------------------------------------------------- #
# Per-region subset enumeration
# --------------------------------------------------------------------------- #
def _build_slice_masks(
    segments: tuple[Segment, ...], region_must_listens: list[MustListen]
) -> tuple[list[tuple[int, int]], list[int], int]:
    """Compress all endpoints into elementary [coords[i], coords[i+1]) slices.

    Returns ``(slices, segment_masks, required_mask)`` where ``segment_masks``
    is aligned with ``segments`` and ``required_mask`` marks every slice that
    belongs to a must-listen period clipped to this region.
    """
    coords_set: set[int] = set()
    for seg in segments:
        coords_set.add(seg.start_ms)
        coords_set.add(seg.end_ms)
    for ml in region_must_listens:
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
    for ml in region_must_listens:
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


def solve_region(
    region: Region, region_must_listens: list[MustListen]
) -> list[LocalOption | None]:
    """Enumerate every subset of this region's segments.

    Returns one entry per local mute tier k = 0..len(segments). Each entry
    is the shortest feasible choice at that tier; ties use the
    lexicographically smallest sorted tuple of muted segment numbers.
    Tiers without a feasible choice are None.
    """
    segments = region.segments
    n = len(segments)
    slices, seg_masks, required_mask = _build_slice_masks(
        segments, region_must_listens
    )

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

    full = size - 1
    # Per tier keep only integers: (duration, muted bit-mask). The muted
    # tuple is derived once for the winning mask afterwards, keeping the
    # hot 2^n loop allocation-free.
    best_mask: list[int | None] = [None] * (n + 1)
    best_duration: list[int] = [0] * (n + 1)
    # Enumerate masks in ascending order: at equal duration the mask whose
    # sorted segment-number tuple is lexicographically smallest wins, and
    # ascending integer masks enumerate exactly that tuple order (bit b
    # maps to segments sorted by segment number inside the region).
    for muted_mask in range(size):
        kept_mask = full ^ muted_mask
        # Every required slice must be covered by a kept segment, otherwise
        # the region contains an inaudible stretch of a must-listen period.
        if required_mask & ~union[kept_mask]:
            continue
        k = muted_mask.bit_count()
        d = duration[kept_mask]
        current = best_mask[k]
        if current is None or d < best_duration[k]:
            best_mask[k] = muted_mask
            best_duration[k] = d

    tiers: list[LocalOption | None] = [None] * (n + 1)
    for k, muted_mask in enumerate(best_mask):
        if muted_mask is None:
            continue
        kept_mask = full ^ muted_mask
        muted = tuple(
            segments[b].seg_index for b in range(n) if muted_mask & (1 << b)
        )
        kept = tuple(
            segments[b].seg_index for b in range(n) if kept_mask & (1 << b)
        )
        tiers[k] = LocalOption(
            muted_count=k,
            duration_ms=best_duration[k],
            muted=muted,
            kept=kept,
        )
    return tiers


# --------------------------------------------------------------------------- #
# Bounded, process-resident region cache
# --------------------------------------------------------------------------- #
_cache_lock = threading.RLock()
_region_cache: dict[object, tuple[tuple[tuple[int, int], ...], list[LocalOption | None]]] = {}
_cache_hits = 0
_cache_misses = 0


def _region_geometry_key(region: Region) -> tuple[tuple[int, int, int], ...]:
    return tuple(
        (s.seg_index, s.start_ms, s.end_ms) for s in region.segments
    )


def _clip_must_listens(
    region: Region, must_listens: list[MustListen]
) -> list[MustListen]:
    """Must-listen periods intersecting this region, clipped to its extent.

    A period spanning a soundtrack gap is already rejected by
    :func:`find_audibility_gap`; anything reaching here overlaps at most one
    region and the clipped interval stays fully inside it.
    """
    clipped: list[MustListen] = []
    for ml in must_listens:
        lo = max(ml.start_ms, region.start_ms)
        hi = min(ml.end_ms, region.end_ms)
        if lo < hi:
            clipped.append(MustListen(lo, hi))
    return clipped


def _must_listen_signature(
    region_must_listens: list[MustListen],
) -> tuple[tuple[int, int], ...]:
    return tuple(
        sorted((ml.start_ms, ml.end_ms) for ml in region_must_listens)
    )


def solve_region_cached(
    region: Region, must_listens: list[MustListen]
) -> RegionResult:
    """Return the region's tier table, reusing the resident cache when valid.

    Only the cache entry of a region whose own geometry or clipped
    must-listen signature changes is replaced; entries of untouched regions
    remain valid and are reused. The dictionary never holds more than one
    entry per current region.
    """
    global _cache_hits, _cache_misses

    geometry = _region_geometry_key(region)
    clipped = _clip_must_listens(region, must_listens)
    signature = _must_listen_signature(clipped)

    with _cache_lock:
        cached = _region_cache.get(geometry)
        if cached is not None and cached[0] == signature:
            _cache_hits += 1
            return RegionResult(
                region=region,
                must_listen_signature=signature,
                local_tiers=cached[1],
                cached=True,
            )
        _cache_misses += 1
        tiers = solve_region(region, clipped)
        _region_cache[geometry] = (signature, tiers)
        return RegionResult(
            region=region,
            must_listen_signature=signature,
            local_tiers=tiers,
            cached=False,
        )


def invalidate_region_cache() -> None:
    """Drop every cached region solution (call when segments change)."""
    with _cache_lock:
        _region_cache.clear()


def cache_stats() -> dict[str, int]:
    """Test/observability hook: hits, misses and current entry count."""
    with _cache_lock:
        return {
            "hits": _cache_hits,
            "misses": _cache_misses,
            "entries": len(_region_cache),
        }


def reset_cache_stats() -> None:
    """Reset hit/miss counters (entry count reflects the live cache)."""
    global _cache_hits, _cache_misses
    with _cache_lock:
        _cache_hits = 0
        _cache_misses = 0


# --------------------------------------------------------------------------- #
# Global merge across regions
# --------------------------------------------------------------------------- #
def _merge_tiers(
    region_results: list[RegionResult],
) -> dict[int, tuple[int, tuple[int, ...], tuple[int, ...]]]:
    """Combine per-region tier tables into whole-film tiers.

    A whole-film choice is the combination of one local choice per region.
    For each total mute count we keep the shortest combined duration; ties
    use the lexicographically smallest sorted tuple of global segment
    numbers. Region tables are combined one region at a time, so cross-region
    mute combinations are never enumerated exhaustively.
    """
    # state[k] = (duration, muted tuple, kept tuple) for the best global
    # choice muting exactly k segments over the regions merged so far.
    state: dict[int, tuple[int, tuple[int, ...], tuple[int, ...]]] = {
        0: (0, (), ())
    }
    for result in region_results:
        options = [opt for opt in result.local_tiers if opt is not None]
        next_state: dict[
            int, tuple[int, tuple[int, ...], tuple[int, ...]]
        ] = {}
        for k_global, (d_global, muted_global, kept_global) in state.items():
            for option in options:
                k = k_global + option.muted_count
                candidate = (
                    d_global + option.duration_ms,
                    tuple(sorted(muted_global + option.muted)),
                    tuple(sorted(kept_global + option.kept)),
                )
                current = next_state.get(k)
                if current is None or (candidate[0], candidate[1]) < (
                    current[0],
                    current[1],
                ):
                    next_state[k] = candidate
        state = next_state
    return state


def _build_response(
    segments: list[Segment],
    must_listens: list[MustListen],
    region_results: list[RegionResult],
    globally_feasible: bool,
) -> QuotationResponse:
    """Assemble the response with the original field contract."""
    n = len(segments)
    baseline = union_duration([(s.start_ms, s.end_ms) for s in segments])
    must_listen_ms = union_duration(must_listens)

    if not globally_feasible:
        rows = [
            QuotationRow(muted_count=k, feasible=False) for k in range(n + 1)
        ]
    else:
        best = _merge_tiers(region_results)
        rows = []
        for k in range(n + 1):
            winner = best.get(k)
            if winner is None:
                rows.append(QuotationRow(muted_count=k, feasible=False))
                continue
            d, muted_tuple, kept_tuple = winner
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


def compute_quotation_with_cache(
    segments: list[Segment],
    must_listens: list[MustListen],
) -> tuple[QuotationResponse, list[RegionResult]]:
    """Region-based computation using the process-resident region cache.

    Returns the response (identical in shape to :func:`compute_quotation`)
    plus the per-region results so callers/tests can inspect recomputation
    scope.
    """
    # A must-listen period crossing a soundtrack gap cannot be repaired by
    # any mute choice: every tier is infeasible and no region needs solving.
    if find_audibility_gap(must_listens, segments) is not None:
        response = _build_response(segments, must_listens, [], False)
        return response, []

    regions = build_regions(segments)
    region_results = [
        solve_region_cached(region, must_listens) for region in regions
    ]
    # Empty segment set with no must-listen gap: the single k=0 tier that
    # keeps nothing is feasible (zero licensed duration).
    globally_feasible = True
    response = _build_response(
        segments, must_listens, region_results, globally_feasible
    )
    return response, region_results


def compute_quotation(
    segments: list[Segment], must_listens: list[MustListen]
) -> QuotationResponse:
    """Compute every tier k = 0..n of muted segment counts.

    Pure function (same signature as before): regions are decomposed and
    enumerated independently, then merged. For each tier it returns the
    shortest achievable licensed duration and one set of muted segment
    numbers reaching it; tiers without any feasible muted set are reported
    infeasible. It never touches the process-resident cache.
    """
    if find_audibility_gap(must_listens, segments) is not None:
        return _build_response(segments, must_listens, [], False)

    region_results: list[RegionResult] = []
    for region in build_regions(segments):
        clipped = _clip_must_listens(region, must_listens)
        tiers = solve_region(region, clipped)
        region_results.append(
            RegionResult(
                region=region,
                must_listen_signature=_must_listen_signature(clipped),
                local_tiers=tiers,
                cached=False,
            )
        )
    return _build_response(segments, must_listens, region_results, True)
