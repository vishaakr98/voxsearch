from __future__ import annotations

from typing import Any

from pydantic import AliasChoices, BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    embedding_model: str
    llm_model: str
    llm_available: bool
    transcription_model: str
    content: int


class UploadResponse(BaseModel):
    job_id: str
    content_id: str
    files: list[str]
    message: str


class JobResponse(BaseModel):
    job_id: str
    content_id: str
    title: str
    user_email: str
    status: str
    stage: str
    progress: float = Field(ge=0.0, le=1.0)
    detail: str = ""
    error: str = ""
    created_at: str
    updated_at: str


class ChapterSummary(BaseModel):
    chapter_id: int
    chunk_count: int
    start_time: float
    end_time: float


class ContentSummary(BaseModel):
    content_id: str
    title: str
    author: str
    chapter_count: int
    chunk_count: int
    duration_seconds: float
    created_at: str


class ContentDetail(ContentSummary):
    embedding_model: str
    transcription_model: str
    chapters: list[ChapterSummary]


class AskRequest(BaseModel):
    query: str = Field(min_length=1)
    # Accepts the old name for one release. A path alias on /books alone would be a compatibility
    # promise the *body* does not honour: `book_id` is a request field, posted by any client
    # outside this repo, and renaming it silently would 422 every one of them. The in-repo frontend
    # is updated in the same commit, so it is not the client at risk here.
    content_id: str = Field(
        min_length=1, validation_alias=AliasChoices("content_id", "book_id")
    )
    # 0 means no filter, matching the pipeline. A listener at position 0 therefore sees the whole
    # recording; the sentinel is inherited from the specification and documented rather than changed.
    until_chapter: int = Field(default=0, ge=0)
    until_time_seconds: float = Field(default=0.0, ge=0.0)
    session_id: str = ""
    user_email: str = ""


class Citation(BaseModel):
    chapter_id: int
    start_time: float
    end_time: float
    label: str


class RetrievedChunk(BaseModel):
    chapter_id: int
    start_time: float
    end_time: float
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    query_type: str
    query_scope: str
    top_k: int
    audio_references: list[Citation]
    retrieved: list[RetrievedChunk]
    chunks_visible: int
    chunks_total: int
    requery_count: int
    retry_count: int
    self_check: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    elapsed_seconds: float = 0.0


class AudioFile(BaseModel):
    filename: str
    chapter_id: int
    size_bytes: int


class IndexStats(BaseModel):
    content_id: str
    vectors: int
    dimension: int
    embedding_model: str
    chapters: list[int]
    duration_seconds: float
