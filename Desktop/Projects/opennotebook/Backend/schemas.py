"""
Pydantic models for API request/response bodies.
"""
from pydantic import BaseModel, Field


# ── Requests ───────────────────────────────────────────────────────

class IngestRequest(BaseModel):
    repo_url: str = Field(..., example="https://github.com/SWE-agent/test-repo")


class QARequest(BaseModel):
    repo_url: str
    question: str


class SelectIssueRequest(BaseModel):
    repo_url: str
    issue_id: int


class ReviewRequest(BaseModel):
    repo_url: str
    issue_id: int
    decision: str = Field(..., pattern="^(approved|rejected|revise)$")
    feedback: str = ""


# ── Responses ──────────────────────────────────────────────────────

class IngestResponse(BaseModel):
    owner_repo: str
    chunk_count: int
    message: str


class QAResponse(BaseModel):
    answer: str


class IssueListItem(BaseModel):
    issue_id: int
    title: str
    description: str


class IssueListResponse(BaseModel):
    issues: list[IssueListItem]


class AnalysisResponse(BaseModel):
    issue_id: int
    title: str
    description: str
    analysis: str
    patch: str


class ReviewResponse(BaseModel):
    decision: str
    message: str
    patch: str | None = None
