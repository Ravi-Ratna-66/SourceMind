"""Request/response models."""
from __future__ import annotations

from datetime import datetime
from typing import Optional
from uuid import UUID

from pydantic import BaseModel, EmailStr, Field


# -- Auth ---------------------------------------------------------------------

class UserRegister(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=8, max_length=200)
    invite_code: Optional[str] = Field(None, max_length=200)  # SIGNUP_MODE=invite only


class UserLogin(BaseModel):
    email: EmailStr
    password: str


class UserPublic(BaseModel):
    id: UUID
    email: EmailStr
    created_at: datetime


# -- Ingestion --------------------------------------------------------------

class VideoIngestRequest(BaseModel):
    youtube_url: str = Field(..., description="Full YouTube URL")


class IngestResponse(BaseModel):
    source_id: UUID
    status: str
    message: str


# -- Sources ----------------------------------------------------------------

class SourceListItem(BaseModel):
    id: UUID
    source_type: str
    title: str
    status: str
    page_count: Optional[int] = None
    duration_s: Optional[int] = None
    eval_score: Optional[float] = None
    created_at: datetime


class EvalResultModel(BaseModel):
    faithfulness: Optional[float] = None
    answer_relevancy: Optional[float] = None
    context_recall: Optional[float] = None
    context_precision: Optional[float] = None
    overall_score: Optional[float] = None
    eval_questions: Optional[list[dict]] = None


class SourceDetail(BaseModel):
    id: UUID
    source_type: str
    title: str
    status: str
    page_count: Optional[int] = None
    duration_s: Optional[int] = None
    filename: Optional[str] = None
    youtube_url: Optional[str] = None
    error_message: Optional[str] = None
    created_at: datetime
    eval_results: Optional[EvalResultModel] = None


class DeleteResponse(BaseModel):
    message: str


# -- Chat -------------------------------------------------------------------

class ChatHistoryItem(BaseModel):
    role: str
    content: str
