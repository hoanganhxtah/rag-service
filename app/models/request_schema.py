"""Request schemas for the RAG service."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, field_validator


class RetrieveRequest(BaseModel):
    """Input của ``POST /retrieve``."""

    query: str = Field(
        ...,
        min_length=1,
        description="Câu truy vấn cần tìm trong knowledge base",
    )

    @field_validator("query")
    @classmethod
    def _strip_non_empty_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query không được chỉ chứa khoảng trắng")
        return cleaned
    top_k: Optional[int] = Field(
        None,
        ge=1,
        le=100,
        description="Số document lấy ra. null → dùng mặc định của service.",
    )
    score_threshold: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description=(
            "Ngưỡng dense similarity tối thiểu (0..1) để lọc nhiễu trước khi RRF. "
            "null → dùng RAG_SCORE_THRESHOLD."
        ),
    )


class IngestRequest(BaseModel):
    """Input của ``POST /ingest``.

    Để trống ``folder`` thì dùng ``RAG_INGEST_DATA_FOLDER``.
    """

    folder: Optional[str] = Field(
        None,
        description="Thư mục cần ingest. null → dùng RAG_INGEST_DATA_FOLDER.",
    )
    skip_if_not_empty: bool = Field(
        True,
        description=(
            "Bỏ qua nếu collection đã có document. Mặc định true để tránh "
            "ingest trùng do gọi lặp — hiện chưa có cơ chế upsert theo doc id."
        ),
    )
