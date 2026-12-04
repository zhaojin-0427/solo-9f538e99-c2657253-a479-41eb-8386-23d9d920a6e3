"""End-to-end HTTP tests against the FastAPI app."""
from __future__ import annotations


def _put_segments(client, segments):
    return client.put("/segments", json={"segments": segments})


def test_health_and_empty_quotation(client):
    assert client.get("/health").json() == {"status": "ok"}
    data = client.get("/quotation").json()
    assert data["segment_count"] == 0
    assert data["globally_feasible"] is True
    assert data["snapshot_stable"] is True
    assert len(data["rows"]) == 1


def test_segment_crud_and_limit(client):
    r = _put_segments(
        client,
        [
            {"seg_index": 1, "start_ms": 0, "end_ms": 100},
            {"seg_index": 2, "start_ms": 150, "end_ms": 300},
        ],
    )
    assert r.status_code == 200
    assert len(r.json()) == 2

    # Add one more segment.
    r = client.post(
        "/segments", json={"seg_index": 3, "start_ms": 400, "end_ms": 500}
    )
    assert r.status_code == 201
    assert r.json()["seg_index"] == 3

    # Replacing an existing segment number updates it in place.
    r = client.post(
        "/segments", json={"seg_index": 2, "start_ms": 150, "end_ms": 320}
    )
    assert r.status_code == 201
    assert client.get("/segments").json()[1]["end_ms"] == 320

    # Duplicate segment numbers in a batch are rejected.
    r = _put_segments(
        client,
        [
            {"seg_index": 1, "start_ms": 0, "end_ms": 10},
            {"seg_index": 1, "start_ms": 20, "end_ms": 30},
        ],
    )
    assert r.status_code == 422

    # 19 segments exceed the cap.
    r = _put_segments(
        client,
        [
            {"seg_index": i, "start_ms": i * 10, "end_ms": i * 10 + 5}
            for i in range(1, 20)
        ],
    )
    assert r.status_code == 422

    # Delete + 404.
    assert client.delete("/segments/3").status_code == 204
    assert client.delete("/segments/3").status_code == 404


def test_segment_validation_end_before_start(client):
    r = client.post("/segments", json={"seg_index": 1, "start_ms": 100, "end_ms": 50})
    assert r.status_code == 422


def test_must_listen_crud(client):
    r = client.post("/must-listen", json={"start_ms": 10, "end_ms": 80})
    assert r.status_code == 201
    period_id = r.json()["id"]
    assert "created_at" in r.json()
    assert len(client.get("/must-listen").json()) == 1

    assert client.delete(f"/must-listen/{period_id}").status_code == 204
    assert client.delete(f"/must-listen/{period_id}").status_code == 404


def test_quotation_end_to_end(client):
    _put_segments(
        client,
        [
            {"seg_index": 1, "start_ms": 0, "end_ms": 100},
            {"seg_index": 2, "start_ms": 50, "end_ms": 200},
            {"seg_index": 3, "start_ms": 300, "end_ms": 400},
        ],
    )
    client.post("/must-listen", json={"start_ms": 20, "end_ms": 60})

    data = client.get("/quotation").json()
    assert data["segment_count"] == 3
    assert data["must_listen_count"] == 1
    assert data["must_listen_ms"] == 40
    # Union: [0,200) + [300,400) = 300ms.
    assert data["baseline_licensed_ms"] == 300
    assert len(data["rows"]) == 4

    by_k = {row["muted_count"]: row for row in data["rows"]}
    # Must-listen [20,60): seg1 covers [20,50), seg2 covers [50,60),
    # so both must stay; only seg3 is freely mutable at k=1... except
    # muting seg2 also works because seg1 alone covers [20,50) while the
    # remaining [50,60) is covered by seg1 too ([0,100)) -> seg2 is muteable.
    assert by_k[0]["min_licensed_ms"] == 300
    assert by_k[1]["muted_segments"] == [2]
    assert by_k[1]["min_licensed_ms"] == 200
    assert by_k[1]["saved_ms"] == 100
    # k=2: keep only seg1, mute seg2 + seg3 (100ms still audible).
    assert by_k[2]["feasible"] is True
    assert by_k[2]["muted_segments"] == [2, 3]
    assert by_k[2]["min_licensed_ms"] == 100
    # k=3 impossible: nothing covers the must-listen period.
    assert by_k[3]["feasible"] is False


def test_quotation_reflects_newly_added_must_listen(client):
    _put_segments(
        client,
        [
            {"seg_index": 1, "start_ms": 0, "end_ms": 100},
            {"seg_index": 2, "start_ms": 200, "end_ms": 300},
        ],
    )
    before = client.get("/quotation").json()
    assert all(row["feasible"] for row in before["rows"])

    # Director marks a must-listen period inside segment 2.
    client.post("/must-listen", json={"start_ms": 210, "end_ms": 240})
    after = client.get("/quotation").json()
    by_k = {row["muted_count"]: row for row in after["rows"]}
    assert by_k[1]["feasible"] is True
    assert by_k[1]["muted_segments"] == [1]  # only seg1 can be muted
    assert by_k[2]["feasible"] is False


def test_demo_reset(client):
    _put_segments(client, [{"seg_index": 1, "start_ms": 0, "end_ms": 10}])
    client.post("/must-listen", json={"start_ms": 0, "end_ms": 5})
    assert client.post("/demo/reset").status_code == 204
    assert client.get("/segments").json() == []
    assert client.get("/must-listen").json() == []
    data = client.get("/quotation").json()
    assert data["segment_count"] == 0


def test_region_cache_reused_across_annotation_edits(client):
    from app.solver import (
        cache_stats,
        invalidate_region_cache,
        reset_cache_stats,
    )

    invalidate_region_cache()
    reset_cache_stats()
    # Three disjoint soundtrack regions.
    _put_segments(
        client,
        [
            {"seg_index": 1, "start_ms": 0, "end_ms": 100},
            {"seg_index": 2, "start_ms": 200, "end_ms": 300},
            {"seg_index": 3, "start_ms": 400, "end_ms": 500},
        ],
    )
    client.get("/quotation")  # warm: one miss per region
    assert cache_stats()["entries"] == 3

    # An annotation edit only re-solves the region it touches.
    reset_cache_stats()
    client.post("/must-listen", json={"start_ms": 210, "end_ms": 240})
    client.get("/quotation")
    stats = cache_stats()
    assert stats["misses"] == 1 and stats["hits"] == 2
    assert stats["entries"] == 3  # bounded: still one entry per region

    # Changing segment geometry invalidates the whole cache.
    client.post(
        "/segments", json={"seg_index": 3, "start_ms": 400, "end_ms": 520}
    )
    assert cache_stats()["entries"] == 0
    reset_cache_stats()
    client.get("/quotation")
    assert cache_stats()["misses"] == 3
    assert cache_stats()["entries"] == 3


def test_cross_gap_must_listen_makes_all_tiers_infeasible(client):
    _put_segments(
        client,
        [
            {"seg_index": 1, "start_ms": 0, "end_ms": 100},
            {"seg_index": 2, "start_ms": 200, "end_ms": 300},
        ],
    )
    # The period crosses the music-free gap [100,200).
    client.post("/must-listen", json={"start_ms": 50, "end_ms": 250})
    data = client.get("/quotation").json()
    assert data["globally_feasible"] is False
    assert all(row["feasible"] is False for row in data["rows"])
