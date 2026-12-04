"""FastAPI application: music licensing quotation API.

Run locally:  uvicorn app.main:app --reload
Container:    docker compose up  ->  http://localhost:8000/docs
"""
from __future__ import annotations

import sqlite3
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, status

from . import config
from .database import get_conn, init_db
from .models import (
    MustListenIn,
    MustListenOut,
    QuotationResponse,
    SegmentBatchIn,
    SegmentIn,
    SegmentOut,
)
from .quotation_service import build_quotation
from .solver import invalidate_region_cache


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="配乐静音询价 API",
    description=(
        "同一首曲子在成片中的至多 18 段配乐，按可整段静音建模；"
        "导演另标必听时段。询价表按静音段数逐档给出最短授权时长与一组静音段号，"
        "不可行的档同样列出。"
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# --------------------------------------------------------------------------- #
# Segments
# --------------------------------------------------------------------------- #
@app.get("/segments", response_model=list[SegmentOut], tags=["配乐段"])
def list_segments(conn: sqlite3.Connection = Depends(get_conn)) -> list[dict]:
    rows = conn.execute(
        "SELECT id, seg_index, start_ms, end_ms FROM segments ORDER BY seg_index"
    ).fetchall()
    return [dict(r) for r in rows]


@app.put("/segments", response_model=list[SegmentOut], tags=["配乐段"])
def replace_segments(
    payload: SegmentBatchIn, conn: sqlite3.Connection = Depends(get_conn)
) -> list[SegmentOut]:
    """Replace the whole segment set (at most 18 segments)."""
    segments = payload.segments
    if len(segments) > config.MAX_SEGMENTS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"配乐段至多 {config.MAX_SEGMENTS} 段，收到 {len(segments)} 段",
        )
    indices = [s.seg_index for s in segments]
    if len(set(indices)) != len(indices):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="段号不得重复",
        )
    for s in segments:
        if s.end_ms <= s.start_ms:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"段 {s.seg_index} 的 end_ms 必须晚于 start_ms",
            )
    with conn:
        conn.execute("DELETE FROM segments")
        conn.executemany(
            "INSERT INTO segments (seg_index, start_ms, end_ms) VALUES (?, ?, ?)",
            [(s.seg_index, s.start_ms, s.end_ms) for s in segments],
        )
    # Segment geometry changed: cached per-region solutions are stale.
    invalidate_region_cache()
    return list_segments(conn)


@app.post("/segments", response_model=SegmentOut, status_code=201, tags=["配乐段"])
def add_segment(
    payload: SegmentIn, conn: sqlite3.Connection = Depends(get_conn)
) -> SegmentOut:
    """Append a segment, or replace an existing one with the same number."""
    if payload.end_ms <= payload.start_ms:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="end_ms 必须晚于 start_ms",
        )
    count = conn.execute("SELECT COUNT(*) AS c FROM segments").fetchone()["c"]
    exists = conn.execute(
        "SELECT 1 FROM segments WHERE seg_index = ?", (payload.seg_index,)
    ).fetchone()
    if exists is None and count >= config.MAX_SEGMENTS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"配乐段至多 {config.MAX_SEGMENTS} 段",
        )
    with conn:
        conn.execute(
            """
            INSERT INTO segments (seg_index, start_ms, end_ms)
            VALUES (?, ?, ?)
            ON CONFLICT(seg_index) DO UPDATE SET
                start_ms = excluded.start_ms,
                end_ms   = excluded.end_ms
            """,
            (payload.seg_index, payload.start_ms, payload.end_ms),
        )
    invalidate_region_cache()
    row = conn.execute(
        "SELECT id, seg_index, start_ms, end_ms FROM segments WHERE seg_index = ?",
        (payload.seg_index,),
    ).fetchone()
    return SegmentOut.model_validate(dict(row))


@app.delete("/segments/{seg_index}", status_code=204, tags=["配乐段"])
def delete_segment(
    seg_index: int, conn: sqlite3.Connection = Depends(get_conn)
) -> None:
    with conn:
        cur = conn.execute("DELETE FROM segments WHERE seg_index = ?", (seg_index,))
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail=f"段 {seg_index} 不存在")
    invalidate_region_cache()
    return None


# --------------------------------------------------------------------------- #
# Must-listen periods
# --------------------------------------------------------------------------- #
@app.get(
    "/must-listen",
    response_model=list[MustListenOut],
    tags=["必听时段"],
)
def list_must_listens(
    conn: sqlite3.Connection = Depends(get_conn),
) -> list[dict]:
    rows = conn.execute(
        "SELECT id, start_ms, end_ms, created_at FROM must_listens ORDER BY id"
    ).fetchall()
    return [dict(r) for r in rows]


@app.post(
    "/must-listen",
    response_model=MustListenOut,
    status_code=201,
    tags=["必听时段"],
)
def add_must_listen(
    payload: MustListenIn, conn: sqlite3.Connection = Depends(get_conn)
) -> MustListenOut:
    """The director appends a must-listen period; allowed at any time,
    including while a quotation is being computed."""
    if payload.end_ms <= payload.start_ms:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="end_ms 必须晚于 start_ms",
        )
    with conn:
        cur = conn.execute(
            "INSERT INTO must_listens (start_ms, end_ms) VALUES (?, ?)",
            (payload.start_ms, payload.end_ms),
        )
    row = conn.execute(
        "SELECT id, start_ms, end_ms, created_at FROM must_listens WHERE id = ?",
        (cur.lastrowid,),
    ).fetchone()
    return MustListenOut.model_validate(dict(row))


@app.delete("/must-listen/{period_id}", status_code=204, tags=["必听时段"])
def delete_must_listen(
    period_id: int, conn: sqlite3.Connection = Depends(get_conn)
) -> None:
    with conn:
        cur = conn.execute("DELETE FROM must_listens WHERE id = ?", (period_id,))
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail=f"必听时段 {period_id} 不存在")


# --------------------------------------------------------------------------- #
# Quotation
# --------------------------------------------------------------------------- #
@app.get("/quotation", response_model=QuotationResponse, tags=["询价"])
def get_quotation() -> QuotationResponse:
    """Return the full quotation table.

    The director may append must-listen periods while this request runs.
    After each computation pass the registered periods are re-read; the
    response is only returned when two consecutive snapshots agree, so the
    whole table always reflects the annotations registered at return time.
    ``snapshot_stable=false`` means the data kept changing until the pass
    limit was hit; the table then reflects the last snapshot.
    """
    return build_quotation()


# --------------------------------------------------------------------------- #
# Demo helpers
# --------------------------------------------------------------------------- #
@app.post("/demo/reset", status_code=204, tags=["演示"])
def reset_demo(conn: sqlite3.Connection = Depends(get_conn)) -> None:
    """Clear all data so /docs can start from a clean slate."""
    with conn:
        conn.execute("DELETE FROM segments")
        conn.execute("DELETE FROM must_listens")
    invalidate_region_cache()


@app.get("/health", tags=["演示"])
def health() -> dict[str, str]:
    return {"status": "ok"}
