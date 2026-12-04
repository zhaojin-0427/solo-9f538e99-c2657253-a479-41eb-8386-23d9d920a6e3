"""Quotation service: stable re-read loop around the region-cached solver.

The director may append must-listen periods while a quotation request is
running. After each computation pass the registered periods are re-read from
the database; a response is only returned once two consecutive snapshots
agree, guaranteeing the table reflects every annotation registered at
return time.

The solver decomposes the segments into disjoint soundtrack regions and
keeps a bounded, process-resident cache of per-region solutions. When the
director repeatedly edits one must-listen annotation, only the region
touched by that annotation is re-enumerated; every other region is served
from cache and only the cheap whole-film tier merge is redone.
"""
from __future__ import annotations

from typing import Callable

from .database import connect
from .models import QuotationResponse
from .solver import MustListen, Segment, compute_quotation_with_cache


class Snapshot:
    """Data loaded for one computation pass."""

    __slots__ = ("segments", "must_listens", "must_listen_signature")

    def __init__(
        self,
        segments: list[Segment],
        must_listens: list[MustListen],
        must_listen_signature: tuple[tuple[int, int], ...],
    ) -> None:
        self.segments = segments
        self.must_listens = must_listens
        self.must_listen_signature = must_listen_signature


def load_snapshot() -> Snapshot:
    """Open a short-lived WAL connection and read the current state."""
    conn = connect()
    try:
        seg_rows = conn.execute(
            "SELECT seg_index, start_ms, end_ms FROM segments ORDER BY seg_index"
        ).fetchall()
        ml_rows = conn.execute(
            "SELECT start_ms, end_ms FROM must_listens ORDER BY id"
        ).fetchall()
    finally:
        conn.close()
    signature = tuple((r["start_ms"], r["end_ms"]) for r in ml_rows)
    return Snapshot(
        segments=[
            Segment(r["seg_index"], r["start_ms"], r["end_ms"]) for r in seg_rows
        ],
        must_listens=[MustListen(r["start_ms"], r["end_ms"]) for r in ml_rows],
        must_listen_signature=signature,
    )


def build_quotation(
    max_passes: int = 5,
    observer: Callable[[int], None] | None = None,
    snapshot_loader: Callable[[], Snapshot] = load_snapshot,
) -> QuotationResponse:
    """Recompute until must-listen annotations stop changing.

    ``observer`` is called with the 0-based pass index before each pass
    (tests use it to simulate the director appending a period mid-request).
    ``snapshot_stable`` is False only when data kept changing until
    ``max_passes`` was exhausted; the returned table then reflects the
    final snapshot.
    """
    if max_passes < 1:
        raise ValueError("max_passes 必须 >= 1")

    snapshot = snapshot_loader()
    result: QuotationResponse | None = None
    stable = False
    for attempt in range(max_passes):
        if observer is not None:
            observer(attempt)
        result, _region_results = compute_quotation_with_cache(
            snapshot.segments, snapshot.must_listens
        )
        fresh = snapshot_loader()
        if fresh.must_listen_signature == snapshot.must_listen_signature:
            stable = True
            break
        snapshot = fresh

    assert result is not None
    result.snapshot_stable = stable
    return result
