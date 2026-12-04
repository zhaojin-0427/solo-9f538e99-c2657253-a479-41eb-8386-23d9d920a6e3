"""Tests for the stable re-read loop in quotation_service.

The director can append must-listen periods while a quotation is computed.
The service re-reads the annotations after every pass and only returns once
two consecutive snapshots agree.
"""
from __future__ import annotations

import sqlite3

from app.quotation_service import Snapshot, build_quotation, load_snapshot
from app.solver import MustListen, Segment


_SEGMENTS = [
    Segment(1, 0, 100),
    Segment(2, 200, 300),
]


def test_stable_when_annotations_do_not_change():
    def loader() -> Snapshot:
        return Snapshot(_SEGMENTS, [], ())

    result = build_quotation(max_passes=3, snapshot_loader=loader)
    assert result.snapshot_stable is True
    # Only one pass should have been needed.
    passes: list[int] = []
    build_quotation(
        max_passes=3, snapshot_loader=loader, observer=passes.append
    )
    assert passes == [0]


def test_recomputes_after_mid_request_append_and_returns_latest():
    # Simulate the director appending one must-listen period between the
    # first and the second pass.
    snapshots = [
        Snapshot(_SEGMENTS, [], ()),
        Snapshot(
            _SEGMENTS,
            [MustListen(210, 240)],
            ((210, 240),),
        ),
        Snapshot(
            _SEGMENTS,
            [MustListen(210, 240)],
            ((210, 240),),
        ),
    ]
    seq = iter(snapshots)
    passes: list[int] = []

    result = build_quotation(
        max_passes=5,
        snapshot_loader=lambda: next(seq),
        observer=passes.append,
    )

    assert passes == [0, 1]
    assert result.snapshot_stable is True
    assert result.must_listen_count == 1
    by_k = {row.muted_count: row for row in result.rows}
    # With the new must-listen inside segment 2, muting segment 2 is
    # infeasible; only segment 1 may be muted at k=1.
    assert by_k[1].feasible is True
    assert by_k[1].muted_segments == [1]
    assert by_k[2].feasible is False


def test_unstable_when_annotations_keep_changing():
    # Every loader call returns a fresh signature: the pass limit is hit.
    counter = {"n": 0}

    def loader() -> Snapshot:
        counter["n"] += 1
        sig = ((counter["n"], counter["n"] + 1),)
        return Snapshot(_SEGMENTS, [MustListen(*sig[0])], sig)

    result = build_quotation(max_passes=3, snapshot_loader=loader)
    assert result.snapshot_stable is False
    # The table still reflects the final snapshot (3rd appended period).
    assert result.must_listen_count == 1
    assert result.must_listen_ms == 1


def test_real_db_wal_concurrent_writer_and_reader(db_path):
    """Integration test: another SQLite connection inserts while building."""
    from app import quotation_service as qs
    from app.database import init_db

    init_db(str(db_path))

    writer = sqlite3.connect(str(db_path), timeout=10)
    writer.execute(
        "INSERT INTO segments (seg_index, start_ms, end_ms) VALUES (1, 0, 100)"
    )
    writer.execute(
        "INSERT INTO segments (seg_index, start_ms, end_ms) VALUES (2, 200, 300)"
    )
    writer.commit()

    def director_appends(attempt: int) -> None:
        if attempt == 0:
            writer.execute(
                "INSERT INTO must_listens (start_ms, end_ms) VALUES (210, 240)"
            )
            writer.commit()

    result = qs.build_quotation(max_passes=5, observer=director_appends)
    writer.close()

    assert result.snapshot_stable is True
    assert result.must_listen_count == 1
    by_k = {row.muted_count: row for row in result.rows}
    assert by_k[1].muted_segments == [1]
    assert by_k[2].feasible is False


def test_load_snapshot_reads_registered_rows(db_path):
    from app.database import init_db

    init_db(str(db_path))
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "INSERT INTO segments (seg_index, start_ms, end_ms) VALUES (2, 5, 9)"
    )
    conn.execute(
        "INSERT INTO must_listens (start_ms, end_ms) VALUES (6, 8)"
    )
    conn.commit()
    conn.close()

    snap = load_snapshot()
    assert snap.segments == [Segment(2, 5, 9)]
    assert snap.must_listens == [MustListen(6, 8)]
    assert snap.must_listen_signature == ((6, 8),)


def test_mid_request_append_recomputes_only_affected_region():
    # Three disjoint regions; the appended period touches only region 2.
    segs = [
        Segment(1, 0, 100),
        Segment(2, 200, 300),
        Segment(3, 400, 500),
    ]
    snapshots = [
        Snapshot(segs, [], ()),
        Snapshot(segs, [MustListen(210, 240)], ((210, 240),)),
        Snapshot(segs, [MustListen(210, 240)], ((210, 240),)),
    ]
    seq = iter(snapshots)
    passes: list[int] = []

    from app.solver import cache_stats, invalidate_region_cache, reset_cache_stats

    invalidate_region_cache()
    reset_cache_stats()
    result = build_quotation(
        max_passes=5,
        snapshot_loader=lambda: next(seq),
        observer=passes.append,
    )

    assert passes == [0, 1]
    assert result.snapshot_stable is True
    # Pass 1: three cold regions; pass 2: only region 2 re-enumerated and
    # regions 1 and 3 served from the resident cache.
    stats = cache_stats()
    assert stats["misses"] == 4
    assert stats["hits"] == 2
    assert stats["entries"] == 3
