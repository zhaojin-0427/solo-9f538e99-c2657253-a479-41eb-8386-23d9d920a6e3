"""Unit tests for the pure quotation solver."""
from __future__ import annotations

from app.solver import MustListen, Segment, compute_quotation


def _by_k(result) -> dict[int, object]:
    return {row.muted_count: row for row in result.rows}


def test_disjoint_segments_no_must_listen_all_tiers_feasible():
    # Two disjoint segments: [0,100), [200,300) -> baseline 200ms.
    segs = [Segment(1, 0, 100), Segment(2, 200, 300)]
    result = compute_quotation(segs, [])

    assert result.segment_count == 2
    assert result.baseline_licensed_ms == 200
    assert result.globally_feasible is True
    rows = _by_k(result)

    assert rows[0].feasible and rows[0].min_licensed_ms == 200
    assert rows[0].muted_segments == []
    assert rows[1].feasible and rows[1].min_licensed_ms == 100
    assert rows[1].saved_ms == 100
    assert rows[1].muted_segments == [1]  # both save 100, smaller number wins
    assert rows[2].feasible and rows[2].min_licensed_ms == 0
    assert rows[2].muted_segments == [1, 2]
    assert rows[2].kept_segments == []


def test_overlapping_segments_counted_once():
    # Overlap [100,150) counted once; union = [0,200) = 200ms.
    segs = [Segment(1, 0, 150), Segment(2, 100, 200)]
    result = compute_quotation(segs, [])
    assert result.baseline_licensed_ms == 200

    rows = _by_k(result)
    # Muting segment 2 leaves seg1 = 100ms; muting seg1 leaves seg2 = 100ms.
    assert rows[1].min_licensed_ms == 100
    assert rows[1].muted_segments == [1]
    assert rows[2].min_licensed_ms == 0


def test_must_listen_makes_tiers_infeasible():
    # Must-listen [50,120): seg1 [0,100) and seg2 [50,200) each cover part.
    # Muting seg1 leaves seg2 covering the whole period, muting seg2 leaves
    # only seg1 which misses [100,120); muting both is impossible.
    segs = [Segment(1, 0, 100), Segment(2, 50, 200)]
    result = compute_quotation(segs, [MustListen(50, 120)])

    assert result.must_listen_ms == 70
    assert result.globally_feasible is True
    rows = _by_k(result)
    assert rows[0].feasible is True
    # k=1: only muting seg1 works (seg2 alone covers the period).
    assert rows[1].feasible is True
    assert rows[1].muted_segments == [1]
    assert rows[1].min_licensed_ms == 150
    # k=2: nothing covers the must-listen period anymore.
    assert rows[2].feasible is False
    assert rows[2].min_licensed_ms is None


def test_must_listen_requiring_both_segments_blocks_single_mutes():
    # Must-listen [20,120): seg1 alone misses [100,120), seg2 alone misses
    # [20,50); hence both segments must stay and every mute tier is blocked.
    segs = [Segment(1, 0, 100), Segment(2, 50, 200)]
    result = compute_quotation(segs, [MustListen(20, 120)])
    rows = _by_k(result)
    assert rows[0].feasible is True
    assert rows[1].feasible is False
    assert rows[1].muted_segments == []
    assert rows[2].feasible is False


def test_must_listen_inside_one_segment_only_that_one_must_stay():
    # Must-listen [10,40) sits entirely inside segment 1.
    segs = [Segment(1, 0, 100), Segment(2, 150, 250)]
    result = compute_quotation(segs, [MustListen(10, 40)])
    rows = _by_k(result)

    # k=0 feasible; k=1 only muting segment 2 works (100ms kept).
    assert rows[1].feasible is True
    assert rows[1].muted_segments == [2]
    assert rows[1].min_licensed_ms == 100
    # k=2 impossible: nothing covers the must-listen period.
    assert rows[2].feasible is False


def test_continuous_audibility_requires_full_coverage_not_just_overlap():
    # Two segments with a gap inside the must-listen period.
    # seg1 [0,100), seg2 [150,300); must-listen [50,200).
    segs = [Segment(1, 0, 100), Segment(2, 150, 300)]
    result = compute_quotation(segs, [MustListen(50, 200)])
    rows = _by_k(result)
    # Even keeping everything, the gap [100,150) breaks continuity.
    assert result.globally_feasible is False
    assert all(row.feasible is False for row in result.rows)
    assert result.must_listen_ms == 150


def test_must_listen_outside_all_music_is_globally_infeasible():
    segs = [Segment(1, 0, 100)]
    result = compute_quotation(segs, [MustListen(200, 300)])
    assert result.globally_feasible is False
    rows = _by_k(result)
    assert rows[0].feasible is False and rows[1].feasible is False


def test_empty_segments():
    result = compute_quotation([], [])
    assert result.segment_count == 0
    assert result.baseline_licensed_ms == 0
    assert len(result.rows) == 1
    assert result.rows[0].muted_count == 0
    assert result.rows[0].feasible is True
    assert result.rows[0].min_licensed_ms == 0

    result_ml = compute_quotation([], [MustListen(0, 10)])
    assert result_ml.globally_feasible is False
    assert result_ml.rows[0].feasible is False


def test_three_segments_mixed_overlap_full_table():
    # seg1 [0,100), seg2 [50,150), seg3 [300,400); baseline union = 250ms.
    segs = [
        Segment(1, 0, 100),
        Segment(2, 50, 150),
        Segment(3, 300, 400),
    ]
    result = compute_quotation(segs, [MustListen(20, 60)])
    rows = _by_k(result)

    # Must-listen [20,60) needs seg1 (seg2 only starts at 50, and [20,50)
    # would be silent). So seg1 must stay; seg2/seg3 may be muted.
    assert rows[0].feasible and rows[0].min_licensed_ms == 250
    # k=1 best: mute seg3 -> lose 100, keep 150.
    assert rows[1].min_licensed_ms == 150
    assert rows[1].muted_segments == [3]
    # k=2 best: mute seg2 + seg3 -> only seg1 = 100ms.
    assert rows[2].feasible
    assert rows[2].muted_segments == [2, 3]
    assert rows[2].min_licensed_ms == 100
    # k=3 impossible (seg1 required).
    assert rows[3].feasible is False


def test_tie_break_lexicographically_smallest_segment_numbers():
    segs = [Segment(7, 0, 100), Segment(3, 200, 300), Segment(11, 400, 500)]
    result = compute_quotation(segs, [])
    rows = _by_k(result)
    # All single-segment mutes save 100ms; smallest segment number is 3.
    assert rows[1].muted_segments == [3]
    # Every pair saves 200ms; the lexicographically smallest sorted tuple
    # of muted segment numbers is (3, 7) — independent of the order in
    # which subset enumeration visits the regions.
    assert rows[2].muted_segments == [3, 7]


def test_multiple_must_listen_periods_union_duration():
    segs = [Segment(1, 0, 500)]
    result = compute_quotation(
        segs, [MustListen(0, 100), MustListen(200, 350)]
    )
    # Union of must-listen slices = 100 + 150 = 250ms.
    assert result.must_listen_ms == 250
    rows = _by_k(result)
    assert rows[0].feasible is True
    assert rows[1].feasible is False
