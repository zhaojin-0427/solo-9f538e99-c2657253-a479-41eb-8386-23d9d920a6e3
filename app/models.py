"""Pydantic request/response models."""
from __future__ import annotations

from pydantic import BaseModel, Field

from .config import MAX_SEGMENTS


class SegmentIn(BaseModel):
    seg_index: int = Field(ge=1, le=MAX_SEGMENTS, description="段号，1-18")
    start_ms: int = Field(ge=0, description="起始毫秒（含）")
    end_ms: int = Field(ge=1, description="结束毫秒（不含），须晚于 start_ms")


class SegmentBatchIn(BaseModel):
    segments: list[SegmentIn] = Field(
        description=f"整批替换的配乐段，至多 {MAX_SEGMENTS} 段"
    )


class MustListenIn(BaseModel):
    start_ms: int = Field(ge=0, description="必听时段起始毫秒（含）")
    end_ms: int = Field(ge=1, description="必听时段结束毫秒（不含），须晚于 start_ms")


class SegmentOut(SegmentIn):
    id: int

    model_config = {"from_attributes": True}


class MustListenOut(MustListenIn):
    id: int
    created_at: str

    model_config = {"from_attributes": True}


class QuotationRow(BaseModel):
    muted_count: int = Field(description="静音段数档位 k（0=全留，n=全关）")
    feasible: bool = Field(description="该档是否存在满足必听约束的静音方案")
    min_licensed_ms: int | None = Field(
        default=None, description="该档可达的最短授权时长（毫秒），不可行为 null"
    )
    saved_ms: int | None = Field(
        default=None, description="相对全留基线少买的毫秒数，不可行为 null"
    )
    muted_segments: list[int] = Field(
        default_factory=list, description="达到该最短时长的一组静音段号；不可行为空"
    )
    kept_segments: list[int] = Field(
        default_factory=list, description="对应保留的段号；不可行为空"
    )


class QuotationResponse(BaseModel):
    segment_count: int
    must_listen_count: int
    must_listen_ms: int = Field(description="必听时段并集总时长（毫秒）")
    baseline_licensed_ms: int = Field(description="全留时的授权时长（毫秒，重叠只计一次）")
    globally_feasible: bool = Field(
        description="是否至少存在一个可行方案；为 false 时所有档位均不可行"
    )
    snapshot_stable: bool = Field(
        description="返回前必听标注是否已稳定（计算期间无新增写入）"
    )
    rows: list[QuotationRow] = Field(description="按静音段数从全留到全关逐档列出")
