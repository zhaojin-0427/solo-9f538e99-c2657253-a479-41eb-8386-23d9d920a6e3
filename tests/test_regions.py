"""Cross-region behaviour of the region-decomposing solver.

Covers:
* region decomposition (overlap-connected components),
* must-listen periods spanning a soundtrack gap -> all tiers infeasible,
* per-region accounting merged into one whole-film quotation,
* lexicographic tie-breaking across regions,
* brute-force equivalence against a full 2^n enumeration on random
  instances, including overlapping clusters and cross-region annotations.
"""
from __future__ import annotations

import itertools
import random

import pytest

from app.solver import (
    MustListen,
    Segment,
    build_regions,
    compute_quotation,
    find_audibility_gap,
    union_duration,
)


# --------------------------------------------------------------------------- #
# Region decomposition
# --------------------------------------------------------------------------- #
def test_segments_split_into_overlap_connected_regions():
    segs = [
        Segment(1, 0, 100),
        Segment(2, 50, 200),     # overlaps seg1 -> same region
        Segment(3, 300, 400),    # disjoint -> new region
        Segment(4, 350, 500),    # overlaps seg3
        Segment(5, 600, 700),    # disjoint -> third region
    ]
    regions = build_regions(segs)
    assert len(regions) == 3
    assert {s.seg_index for s in regions[0].segments} == {1, 2}
    assert {s.seg_index for s in regions[1].segments} == {3, 4}
    assert {s.seg_index for s in regions[2].segments} == {5}
    # Region extents are the extents of their union.
    assert (regions[0].start_ms, regions[0].end_ms) == (0, 200)
    assert (regions[1].start_ms, regions[1].end_ms) == (300, 500)
    assert (regions[2].start_ms, regions[2].end_ms) == (600, 700)


def test_touching_segments_form_separate_regions():
    # Half-open ranges touching at one instant do not overlap.
    segs = [Segment(1, 0, 100), Segment(2, 100, 200)]
    regions = build_regions(segs)
    assert len(regions) == 2
    assert [r.segments[0].seg_index for r in regions] == [1, 2]


def test_single_overlapping_cluster_is_one_region():
    segs = [
        Segment(3, 0, 100),
        Segment(1, 90, 200),
        Segment(2, 150, 300),
    ]
    regions = build_regions(segs)
    assert len(regions) == 1
    # Inside a region segments are ordered by segment number.
    assert [s.seg_index for s in regions[0].segments] == [1, 2, 3]


# --------------------------------------------------------------------------- #
# Cross-region must-listen semantics
# --------------------------------------------------------------------------- #
def test_must_listen_crossing_silence_gap_makes_every_tier_infeasible():
    # Region A: [0,100), region B: [200,300); gap [100,200) has no music.
    segs = [Segment(1, 0, 100), Segment(2, 200, 300)]
    result = compute_quotation(segs, [MustListen(50, 250)])

    assert result.globally_feasible is False
    assert result.must_listen_ms == 200
    assert all(row.feasible is False for row in result.rows)
    # Even keeping every segment, the gap cannot be covered.
    assert find_audibility_gap([MustListen(50, 250)], segs) == (100, 200)


def test_must_listen_crossing_touch_point_is_feasible():
    # Two regions touch at t=100 (zero-duration instant); a must-listen
    # spanning the touch point stays continuously covered.
    segs = [Segment(1, 0, 100), Segment(2, 100, 200)]
    result = compute_quotation(segs, [MustListen(20, 180)])
    assert result.globally_feasible is True
    by_k = {row.muted_count: row for row in result.rows}
    assert by_k[0].feasible is True
    # Muting either segment breaks coverage of the period.
    assert by_k[1].feasible is False
    assert by_k[2].feasible is False


def test_separate_must_listens_in_separate_regions_are_constrained_locally():
    segs = [Segment(1, 0, 100), Segment(2, 200, 300)]
    result = compute_quotation(
        segs, [MustListen(10, 20), MustListen(210, 220)]
    )
    by_k = {row.muted_count: row for row in result.rows}
    # Each region must keep its only segment -> no mute is possible.
    assert by_k[0].feasible is True
    assert by_k[1].feasible is False
    assert by_k[2].feasible is False


def test_annotation_in_one_region_leaves_other_region_freely_mutable():
    segs = [Segment(1, 0, 100), Segment(2, 200, 300), Segment(3, 400, 500)]
    result = compute_quotation(segs, [MustListen(10, 20)])  # inside region 1
    by_k = {row.muted_count: row for row in result.rows}
    # Segment 1 locked; segments 2 and 3 can both go.
    assert by_k[1].feasible and by_k[1].muted_segments == [2]
    assert by_k[2].feasible and by_k[2].muted_segments == [2, 3]
    assert by_k[3].feasible is False


def test_union_duration_helper():
    assert union_duration([MustListen(0, 100), MustListen(50, 150)]) == 150
    assert union_duration([MustListen(0, 10), MustListen(20, 30)]) == 20
    assert union_duration([]) == 0


# --------------------------------------------------------------------------- #
# Audibility gap detection
# --------------------------------------------------------------------------- #
def test_audibility_gap_detects_gap_between_regions():
    segs = [Segment(1, 0, 100), Segment(2, 200, 300)]
    assert find_audibility_gap([MustListen(50, 250)], segs) == (100, 200)


def test_audibility_gap_when_period_starts_before_all_music():
    segs = [Segment(1, 100, 200)]
    assert find_audibility_gap([MustListen(50, 150)], segs) == (50, 100)


def test_audibility_gap_when_period_extends_past_all_music():
    segs = [Segment(1, 100, 200)]
    assert find_audibility_gap([MustListen(150, 250)], segs) == (200, 250)


def test_no_gap_when_covering_segments_start_earlier_than_cursor():
    # Covers overlap/extend backwards; the scan must not mistake an earlier
    # starting cover for a gap. Segment i spans [50i, 50i+500), so the
    # overlap chain covers [50, 1400) continuously.
    segs = [Segment(i, i * 50, i * 50 + 500) for i in range(1, 19)]
    assert find_audibility_gap([MustListen(60, 90)], segs) is None
    assert find_audibility_gap([MustListen(60, 900)], segs) is None
    assert find_audibility_gap([MustListen(1300, 1400)], segs) is None
    # A period starting before the first cover really is uncovered.
    assert find_audibility_gap([MustListen(10, 60)], segs) == (10, 50)


def test_no_gap_with_nested_and_touching_covers():
    segs = [
        Segment(1, 0, 100),
        Segment(2, 10, 90),    # nested inside seg1
        Segment(3, 100, 200),  # touches seg1 (half-open)
    ]
    assert find_audibility_gap([MustListen(0, 200)], segs) is None
    assert find_audibility_gap([MustListen(30, 150)], segs) is None


def test_gap_inside_overlapping_cluster_when_music_has_hole():
    # seg1 and seg2 leave a hole [100,150) inside the must-listen period.
    segs = [Segment(1, 0, 100), Segment(2, 150, 300)]
    assert find_audibility_gap([MustListen(50, 200)], segs) == (100, 150)


def test_no_gap_without_annotations():
    assert find_audibility_gap([], [Segment(1, 0, 10)]) is None


# --------------------------------------------------------------------------- #
# Brute-force equivalence
# --------------------------------------------------------------------------- #
def _brute_force_quotation(segments, must_listens):
    """Reference implementation: full 2^n enumeration, no region split."""
    n = len(segments)
    coords = sorted(
        {
            v
            for s in segments
            for v in (s.start_ms, s.end_ms)
        }
        | {v for m in must_listens for v in (m.start_ms, m.end_ms)}
    )
    slices = [(coords[i], coords[i + 1]) for i in range(len(coords) - 1)]

    def mask_for(start, end):
        mask = 0
        for bit, (lo, hi) in enumerate(slices):
            if start <= lo and hi <= end:
                mask |= 1 << bit
        return mask

    seg_masks = [mask_for(s.start_ms, s.end_ms) for s in segments]
    required = 0
    for ml in must_listens:
        required |= mask_for(ml.start_ms, ml.end_ms)

    size = 1 << n
    union = [0] * size
    duration = [0] * size
    for mask in range(1, size):
        low = mask & -mask
        i = low.bit_length() - 1
        prev = mask ^ low
        added = seg_masks[i] & ~union[prev]
        union[mask] = union[prev] | seg_masks[i]
        duration[mask] = duration[prev] + sum(
            slices[b][1] - slices[b][0]
            for b in range(len(slices))
            if added & (1 << b)
        )

    baseline = duration[size - 1] if n else 0
    best = {}
    for muted_mask in range(size):
        kept = (size - 1) ^ muted_mask
        if required & ~union[kept]:
            continue
        k = muted_mask.bit_count()
        muted_tuple = tuple(
            sorted(
                segments[b].seg_index
                for b in range(n)
                if muted_mask & (1 << b)
            )
        )
        d = duration[kept]
        if k not in best or (d, muted_tuple) < (best[k][0], best[k][1]):
            best[k] = (d, muted_tuple)

    rows = {}
    for k in range(n + 1):
        if k in best:
            d, muted = best[k]
            rows[k] = (True, d, baseline - d, list(muted))
        else:
            rows[k] = (False, None, None, [])
    return baseline, rows


@pytest.mark.parametrize("seed", range(60))
def test_region_solver_matches_brute_force_on_random_instances(seed):
    rng = random.Random(seed)
    n = rng.randint(0, 9)
    # Build segments from a few timeline clusters so multiple regions arise.
    segments = []
    cursor = 0
    numbers = rng.sample(range(1, 19), n)
    for seg_index in numbers:
        if rng.random() < 0.45:
            cursor += rng.randint(50, 300)  # explicit gap -> new region
        start = cursor
        end = start + rng.randint(10, 200)
        segments.append(Segment(seg_index, start, end))
        if rng.random() < 0.5:
            cursor = start  # next segment overlaps this one
        else:
            cursor = end

    horizon = max((s.end_ms for s in segments), default=1000) + 300
    must_listens = []
    for _ in range(rng.randint(0, 3)):
        a = rng.randint(0, max(horizon - 1, 1))
        b = a + rng.randint(1, 250)
        must_listens.append(MustListen(a, b))

    result = compute_quotation(segments, must_listens)
    baseline, brute = _brute_force_quotation(segments, must_listens)

    assert result.baseline_licensed_ms == baseline
    assert result.globally_feasible is any(v[0] for v in brute.values())
    assert len(result.rows) == n + 1
    for row in result.rows:
        feasible, d, saved, muted = brute[row.muted_count]
        assert row.feasible is feasible
        if feasible:
            assert row.min_licensed_ms == d
            assert row.saved_ms == saved
            assert row.muted_segments == muted
            # Kept list is the complement, sorted by segment number.
            all_numbers = sorted(s.seg_index for s in segments)
            assert row.kept_segments == [
                x for x in all_numbers if x not in muted
            ]
        else:
            assert row.min_licensed_ms is None
            assert row.muted_segments == []


def test_region_solver_matches_brute_force_on_overlapping_clusters():
    # Dense hand-built case: two overlapping clusters plus a lone segment.
    segments = [
        Segment(1, 0, 100),
        Segment(2, 80, 190),
        Segment(3, 150, 260),
        Segment(4, 400, 500),
        Segment(5, 470, 600),
        Segment(6, 800, 900),
    ]
    must_listens = [MustListen(20, 60), MustListen(420, 480), MustListen(850, 870)]
    result = compute_quotation(segments, must_listens)
    _baseline, brute = _brute_force_quotation(segments, must_listens)
    for row in result.rows:
        feasible, d, saved, muted = brute[row.muted_count]
        assert row.feasible is feasible
        if feasible:
            assert (row.min_licensed_ms, row.muted_segments) == (d, muted)
            assert row.saved_ms == saved


def test_all_disjoint_segments_region_count_equals_segment_count():
    segs = [Segment(i, i * 100, i * 100 + 50) for i in range(1, 7)]
    regions = build_regions(segs)
    assert len(regions) == 6
    result = compute_quotation(segs, [])
    # Every tier feasible; durations step down by one segment (50ms) each.
    assert all(row.feasible for row in result.rows)
    assert [row.min_licensed_ms for row in result.rows] == [
        300, 250, 200, 150, 100, 50, 0
    ]
    # Lexicographic winners across the disjoint regions.
    assert result.rows[1].muted_segments == [1]
    assert result.rows[3].muted_segments == [1, 2, 3]


def test_infeasible_tiers_inside_a_region_still_listed_globally():
    # Region A: two segments both required (must-listen [20,120)).
    # Region B: one free segment. Feasible global tiers: k=0 and k=1
    # (only the free segment may be muted); k>=2 infeasible.
    segs = [
        Segment(1, 0, 100),
        Segment(2, 50, 200),
        Segment(3, 300, 400),
    ]
    result = compute_quotation(segs, [MustListen(20, 120)])
    by_k = {row.muted_count: row for row in result.rows}
    assert by_k[0].feasible is True
    assert by_k[1].feasible is True and by_k[1].muted_segments == [3]
    assert by_k[2].feasible is False
    assert by_k[3].feasible is False


def test_cross_region_lexicographic_tie_break_on_muted_numbers():
    # Three fully disjoint regions with non-contiguous segment numbers.
    segs = [Segment(7, 0, 100), Segment(3, 200, 300), Segment(11, 400, 500)]
    result = compute_quotation(segs, [])
    by_k = {row.muted_count: row for row in result.rows}
    # At k=2 every pair has the same duration; the lexicographically
    # smallest sorted muted tuple is (3, 7), regardless of region order.
    assert by_k[2].muted_segments == [3, 7]
    assert by_k[1].muted_segments == [3]
    # Deterministic across repeated calls.
    again = compute_quotation(segs, [])
    assert again.model_dump() == result.model_dump()


def test_cross_region_duration_tie_prefers_smaller_segment_number():
    # Every segment has length 100 and sits in its own disjoint region,
    # so every single mute saves exactly 100ms; the smallest number wins.
    segs = [
        Segment(9, 0, 100),
        Segment(8, 200, 300),
        Segment(2, 400, 500),
        Segment(5, 600, 700),
    ]
    result = compute_quotation(segs, [])
    by_k = {row.muted_count: row for row in result.rows}
    assert by_k[1].muted_segments == [2]
    # At k=2 the lexicographically smallest pair globally is (2, 5).
    assert by_k[2].muted_segments == [2, 5]


def test_per_region_duration_accounted_independently_and_summed():
    # Two disjoint regions, each with an internal overlap counted once.
    segs = [
        Segment(1, 0, 100),
        Segment(2, 80, 200),     # region A union = 200ms
        Segment(3, 400, 500),
        Segment(4, 450, 600),    # region B union = 200ms
    ]
    result = compute_quotation(segs, [])
    assert result.baseline_licensed_ms == 400
    by_k = {row.muted_count: row for row in result.rows}
    # Muting seg2 keeps seg1 = 100ms in region A; region B intact (200ms).
    assert by_k[1].min_licensed_ms == 300
    # Muting one segment in each region keeps 100ms per region = 200ms.
    assert by_k[2].min_licensed_ms == 200
    assert by_k[4].min_licensed_ms == 0


def test_must_listen_in_each_region_locks_both_simultaneously():
    segs = [Segment(1, 0, 100), Segment(2, 200, 300)]
    result = compute_quotation(
        segs, [MustListen(10, 20), MustListen(210, 220)]
    )
    # Both single segments are locked by their local annotation.
    assert result.globally_feasible is True
    by_k = {row.muted_count: row for row in result.rows}
    assert by_k[0].feasible is True
    assert by_k[1].feasible is False
    assert by_k[2].feasible is False
    # Infeasible rows keep the original response shape.
    assert by_k[1].min_licensed_ms is None
    assert by_k[1].saved_ms is None
    assert by_k[1].muted_segments == []
    assert by_k[1].kept_segments == []
