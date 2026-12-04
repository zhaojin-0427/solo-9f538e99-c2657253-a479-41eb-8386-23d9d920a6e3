"""Tests for the bounded, process-resident per-region solution cache.

Requirement: when the director repeatedly adds/removes one must-listen
annotation, regions not touched by that annotation are reused; only the
affected region is re-enumerated. The cache must never grow with the number
of annotation edits and must be invalidated when segment geometry changes.
"""
from __future__ import annotations

import pytest

from app.solver import (
    MustListen,
    Segment,
    cache_stats,
    compute_quotation_with_cache,
    invalidate_region_cache,
    reset_cache_stats,
    solve_region_cached,
)


def _three_regions():
    return [
        Segment(1, 0, 100),
        Segment(2, 200, 300),
        Segment(3, 400, 500),
    ]


@pytest.fixture(autouse=True)
def _clean_cache():
    invalidate_region_cache()
    reset_cache_stats()
    yield
    invalidate_region_cache()
    reset_cache_stats()


def test_first_computation_misses_every_region():
    regions_result = compute_quotation_with_cache(_three_regions(), [])[1]
    assert len(regions_result) == 3
    assert all(r.cached is False for r in regions_result)
    stats = cache_stats()
    assert stats["misses"] == 3
    assert stats["hits"] == 0
    assert stats["entries"] == 3


def test_repeat_computation_without_changes_is_all_cache_hits():
    segs = _three_regions()
    compute_quotation_with_cache(segs, [])
    reset_cache_stats()

    regions_result = compute_quotation_with_cache(segs, [])[1]
    assert all(r.cached is True for r in regions_result)
    stats = cache_stats()
    assert stats["hits"] == 3
    assert stats["misses"] == 0
    assert stats["entries"] == 3  # no new entries created


def test_local_annotation_edit_recomputes_only_its_own_region():
    segs = _three_regions()
    compute_quotation_with_cache(segs, [])  # warm all three regions
    reset_cache_stats()

    # Annotation sits entirely inside region of segment 2 ([200,300)).
    results = compute_quotation_with_cache(
        segs, [MustListen(210, 240)]
    )[1]
    by_seg = {r.region.segments[0].seg_index: r for r in results}

    assert by_seg[1].cached is True
    assert by_seg[2].cached is False  # only this region re-enumerated
    assert by_seg[3].cached is True

    stats = cache_stats()
    assert stats["misses"] == 1
    assert stats["hits"] == 2
    # Entry count stays equal to the number of regions.
    assert stats["entries"] == 3


def test_repeated_edits_to_one_annotation_keep_cache_bounded():
    segs = _three_regions()
    compute_quotation_with_cache(segs, [])

    # Simulate the director adding and removing one annotation many times.
    for i in range(25):
        if i % 2 == 0:
            annotations = [MustListen(210, 210 + (i % 5) + 1)]
        else:
            annotations = []  # removed again
        response, results = compute_quotation_with_cache(segs, annotations)
        # Structural invariants on every recomputation.
        assert len(response.rows) == 4
        assert len(results) == 3

    stats = cache_stats()
    # One entry per region regardless of how many edits happened.
    assert stats["entries"] == 3
    # The two untouched regions keep getting served from cache.
    cached_flags = [
        r.cached
        for r in results
        if r.region.segments[0].seg_index in (1, 3)
    ]
    assert all(cached_flags)


def test_annotation_removal_restores_cached_unconstrained_solution():
    segs = _three_regions()
    compute_quotation_with_cache(segs, [])
    compute_quotation_with_cache(segs, [MustListen(210, 240)])
    reset_cache_stats()

    # Removing the annotation again: the empty-signature solution is
    # recomputed once for region 2, others still hit.
    results = compute_quotation_with_cache(segs, [])[1]
    by_seg = {r.region.segments[0].seg_index: r for r in results}
    assert by_seg[1].cached and by_seg[3].cached
    assert not by_seg[2].cached
    assert cache_stats()["entries"] == 3


def test_cache_invalidation_drops_every_entry():
    compute_quotation_with_cache(_three_regions(), [])
    assert cache_stats()["entries"] == 3

    invalidate_region_cache()
    assert cache_stats()["entries"] == 0

    results = compute_quotation_with_cache(_three_regions(), [])[1]
    assert all(r.cached is False for r in results)


def test_cross_gap_must_listen_skips_region_solving_and_caches_nothing():
    segs = _three_regions()
    compute_quotation_with_cache(segs, [])  # warm cache
    reset_cache_stats()

    # Period crosses the [100,200) gap between region 1 and region 2.
    response, results = compute_quotation_with_cache(
        segs, [MustListen(50, 250)]
    )
    assert results == []
    assert response.globally_feasible is False
    assert all(not row.feasible for row in response.rows)
    # No region recomputation was needed once the gap was detected.
    stats = cache_stats()
    assert stats["misses"] == 0
    assert stats["hits"] == 0
    assert stats["entries"] == 3  # previously cached entries untouched


def test_responses_identical_across_cached_and_uncached_runs():
    segs = [
        Segment(1, 0, 100),
        Segment(2, 80, 190),
        Segment(3, 400, 500),
        Segment(4, 450, 600),
    ]
    annotations = [MustListen(20, 90), MustListen(420, 470)]

    first, _ = compute_quotation_with_cache(segs, annotations)
    second, _ = compute_quotation_with_cache(segs, annotations)
    assert first.model_dump() == second.model_dump()


def test_overlapping_region_recomputed_as_one_unit():
    # Two overlapping segments form a single region; an annotation inside
    # it replaces exactly one cache entry, not one per segment.
    segs = [Segment(1, 0, 100), Segment(2, 50, 200), Segment(3, 400, 500)]
    compute_quotation_with_cache(segs, [])
    assert cache_stats()["entries"] == 2  # two regions only

    reset_cache_stats()
    results = compute_quotation_with_cache(segs, [MustListen(20, 60)])[1]
    assert len(results) == 2
    assert results[0].cached is False  # overlapping region re-solved
    assert results[1].cached is True   # lone region reused
    assert cache_stats()["entries"] == 2


def test_solve_region_cached_returns_same_tiers_on_hit():
    from app.solver import build_regions

    region = build_regions(_three_regions())[1]
    first = solve_region_cached(region, [MustListen(210, 240)])
    second = solve_region_cached(region, [MustListen(210, 240)])
    assert first.cached is False and second.cached is True
    assert first.local_tiers == second.local_tiers
